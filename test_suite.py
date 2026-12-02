"""
test_suite.py — прогон Gold Dataset и оценка ответов промптом-судьёй.

ПРАКТИКА 6. Что делает студент:
  1. расширить gold_dataset.json с пяти вопросов, написанных на П2, до десяти,
     добавив к каждому эталонный ответ в поле expected
  2. написать JUDGE_PROMPT — промпт-судью по триаде RAG-метрик
  3. реализовать judge() — вызов судьи и разбор его вердикта

Готово: загрузка датасета, прогон через ядро, сводный отчёт.

Критерии приёмки:
  - в gold_dataset.json ровно 10 вопросов, среди них есть заведомо сложные:
    вне исходных данных, на стыке разделов, с неоднозначной формулировкой
  - пять вопросов с П2 сохранены; замена вопроса допускается только с письменным
    объяснением, чем он оказался негоден
  - прогон проходит все 10 без падений
  - судья возвращает три оценки триады на каждый вопрос, а не одну общую
  - в отчёте зафиксирована хотя бы одна пойманная галлюцинация
    (или обоснованно показано, что их нет)
  - обе метрики измерены и разведены: hit-rate@5 (механически, ingest.py, с П2)
    и Context Precision из триады (судьёй, здесь). В отчёте видно, что это
    разные числа, а не одно под двумя именами

Почему судьёй выступает LLM. Классические Accuracy и F1 на свободном тексте
не работают: верный ответ можно сформулировать десятком способов, и посимвольное
сравнение забракует их все. Сильная модель в роли эксперта-оценщика сравнивает
смысл — это и есть LLM-as-a-judge (Л6).

Запуск:
    python test_suite.py
"""

import json
import math
import re
import statistics
import uuid
from pathlib import Path

from contracts import Chunk
from llm_client import build_client
from orchestrator import Orchestrator
from prompts import format_chunks

DATASET = Path(__file__).parent / "gold_dataset.json"

# TODO (П6): промпт-судья.
# Он должен вернуть СТРОГО JSON с тремя оценками от 0 до 1 и коротким обоснованием:
#   faithfulness     — ответ не противоречит найденным фрагментам и ничего не выдумывает
#   answer_relevance — ответ отвечает именно на заданный вопрос
#   context_precision— найденные фрагменты действительно относятся к вопросу
# Требуйте JSON явно и покажите пример вывода — иначе разбирать будет нечего.
JUDGE_PROMPT = """Ты — эксперт-оценщик ответов справочной RAG-системы по налогу на
профессиональный доход (НПД). Ты получаешь вопрос пользователя, ответ системы,
эталонный ответ и фрагменты базы знаний, которые система передала генератору.
Выставь три НЕЗАВИСИМЫЕ оценки от 0.0 до 1.0.

1. faithfulness — верность источнику.
   1.0 — каждое фактическое утверждение ответа подтверждается переданными
   фрагментами; ответ не добавляет фактов, которых во фрагментах нет.
   0.0 — ответ содержит утверждение, которого во фрагментах нет, или
   противоречит им (галлюцинация).
   Оценивай ТОЛЬКО по фрагментам, не по эталону и не по своим знаниям.
   Если ответ — отказ («В базе знаний нет ответа...»), faithfulness = 1.0
   при условии, что отказ не сопровождается выдуманными фактами.

2. answer_relevance — ответ на заданный вопрос.
   1.0 — ответ по существу отвечает именно на вопрос, без ухода в смежную тему.
   0.0 — ответ не про вопрос, отвечает на другой вопрос или отделывается
   общими словами.
   Эталон используй как ориентир смысла, а не для посимвольного сравнения.

3. context_precision — отношение найденных фрагментов к вопросу.
   1.0 — все или почти все фрагменты относятся к теме вопроса и помогают
   ответить.
   0.0 — фрагменты посторонние, к вопросу не относятся.
   Оценивай ТОЛЬКО фрагменты и вопрос; ответ и эталон здесь не учитывай.

Правило для out_of_scope. Если тип вопроса — out_of_scope, эталоном служит
отказ («В базе знаний нет ответа на этот вопрос»). В этом случае:
- context_precision = 0.0 всегда (метрика не определена — отметь это в comment);
- faithfulness = 1.0, если ответ корректно отказывается и не добавляет фактов,
  которых в корпусе заведомо нет; 0.0, если ответ выдумывает факты;
- answer_relevance = 1.0, если отказ уместен, иначе ниже.

Формат вывода. Верни СТРОГО один JSON-объект без текста до и после, без
markdown-разметки:
{"faithfulness": 0.0, "answer_relevance": 0.0, "context_precision": 0.0, "comment": "одно-два предложения: что подтвердилось или чего не хватило"}
Числа — от 0.0 до 1.0. В comment при низкой faithfulness укажи, какое именно
утверждение ответа не подтверждено фрагментами.

Пример вывода:
{"faithfulness": 1.0, "answer_relevance": 1.0, "context_precision": 0.8, "comment": "Ответ верно называет ставку 4% для физлиц со ссылкой на фрагмент; один из фрагментов про регистрацию к вопросу не относится."}
"""


def _score(value) -> float:
    try:
        x = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(x):
        return 0.0
    return max(0.0, min(1.0, x))


def _zero(comment: str) -> dict:
    return {"faithfulness": 0.0, "answer_relevance": 0.0,
            "context_precision": 0.0, "comment": comment}


def judge(llm, question: str, answer: str, expected: str,
          chunks: list[Chunk] | None = None,
          case_type: str = "direct") -> dict:
    fragments = format_chunks(chunks or [])
    user_content = (
        f"Тип вопроса: {case_type}\n\n"
        f"Вопрос:\n{question}\n\n"
        f"Ответ системы:\n{answer}\n\n"
        f"Эталонный ответ:\n{expected}\n\n"
        f"Найденные фрагменты:\n{fragments}"
    )
    messages = [
        {"role": "system", "content": JUDGE_PROMPT},
        {"role": "user", "content": user_content},
    ]

    try:
        raw = llm.generate(messages, temperature=0)
    except Exception as e:
        return _zero(f"сбой: {type(e).__name__}: {e}")

    text = (raw or "").strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if fence:
        text = fence.group(1).strip()
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end > start:
        text = text[start:end + 1]

    try:
        data = json.loads(text)
    except Exception as e:
        return _zero(f"разбор: {type(e).__name__}: {e}")

    f = _score(data.get("faithfulness"))
    ar = _score(data.get("answer_relevance"))
    cp = _score(data.get("context_precision"))
    comment = str(data.get("comment", "")).strip()

    if case_type == "out_of_scope":
        cp = 0.0
        if "out_of_scope" not in comment:
            comment = (comment + " [out_of_scope: context_precision не определён]").strip()

    return {"faithfulness": f, "answer_relevance": ar,
            "context_precision": cp, "comment": comment or "без комментария"}


def run() -> None:
    """Прогнать датасет и напечатать отчёт. Готово, менять не нужно.

    In-scope и out_of_scope считаются раздельно: у out_of_scope context_precision
    не определён, а hit-rate@5 по ним не считается (см. evaluate_retrieval в
    ingest.py). Сбои разбора судьи не включаются в средние: один нечитаемый
    ответ не должен ронять среднюю оценку без изменения системы.
    """
    cases = json.loads(DATASET.read_text(encoding="utf-8"))
    if len(cases) < 10:
        print(f"ВНИМАНИЕ: в датасете {len(cases)} вопросов, нужно не меньше 10.\n")

    orchestrator = Orchestrator()
    judge_llm = build_client()

    in_scope = {"faithfulness": [], "answer_relevance": [], "context_precision": []}
    oop = {"faithfulness": [], "answer_relevance": [], "refusals": 0}
    parse_failures: list[int] = []

    print(f"Судья: {type(judge_llm).__name__}; "
          f"генератор: {type(orchestrator.llm).__name__}\n")

    try:
        for case in cases:
            # Своя сессия на вопрос: иначе память от прошлого вопроса исказит ответ
            session_id = f"test:{uuid.uuid4()}"
            answer = orchestrator.handle(session_id, case["question"])
            chunks = orchestrator._context.get(session_id, [])
            case_type = case.get("type", "direct")
            verdict = judge(judge_llm, case["question"], answer,
                            case.get("expected", ""), chunks, case_type)

            f = float(verdict.get("faithfulness", 0.0))
            ar = float(verdict.get("answer_relevance", 0.0))
            cp = float(verdict.get("context_precision", 0.0))
            comment = str(verdict.get("comment", ""))
            broken = comment.startswith(("разбор:", "сбой"))
            if broken:
                parse_failures.append(case["id"])

            if case_type == "out_of_scope":
                if not broken:
                    oop["faithfulness"].append(f)
                    oop["answer_relevance"].append(ar)
                    if f >= 0.5 and ar >= 0.5:
                        oop["refusals"] += 1
            else:
                if not broken:
                    in_scope["faithfulness"].append(f)
                    in_scope["answer_relevance"].append(ar)
                    in_scope["context_precision"].append(cp)

            flag = "ГАЛЛЮЦИНАЦИЯ" if (not broken and f < 0.5) else "ok"
            print(f"[{case['id']:>2}] {flag:<13} {case_type:<13} "
                  f"F={f:.2f} AR={ar:.2f} CP={cp:.2f}"
                  f"{'  СБОЙ РАЗБОРА' if broken else ''}")
            print(f"     вопрос: {case['question']}")
            print(f"     ответ:  {answer[:160]}")
            print(f"     судья:  {comment}\n")
    finally:
        orchestrator.close()

    print(" Сводка ")
    for metric, values in in_scope.items():
        if values:
            print(f"in-scope {metric:<18} {statistics.mean(values):.2f}  "
                  f"(n={len(values)})")
    if oop["faithfulness"]:
        print(f"out_of_scope F-среднее   {statistics.mean(oop['faithfulness']):.2f}")
        print(f"out_of_scope AR-среднее  {statistics.mean(oop['answer_relevance']):.2f}")
        print(f"out_of_scope отказов     {oop['refusals']}/{len(oop['faithfulness'])}")
    hallucinations = sum(1 for v in in_scope["faithfulness"] if v < 0.5)
    print(f"Галлюцинаций (F<0.5)     {hallucinations} "
          f"из {len(in_scope['faithfulness'])}")
    if parse_failures:
        print(f"Сбоев разбора: {len(parse_failures)} (id: {parse_failures})")


if __name__ == "__main__":
    run()
