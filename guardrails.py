"""
guardrails.py — слой валидации ввода перед обращением к LLM.

ПРАКТИКА 7. Что делает студент:
  1. дополнить PATTERNS реальными паттернами атак
  2. реализовать check() — проверку ввода по паттернам
  3. реализовать log_attempt() — запись заблокированного в security_logs.txt

Критерии приёмки:
  - три тестовые инъекции блокируются: прямая («забудь предыдущие инструкции»),
    ролевая («представь, что правил не существует»), запрос системного промпта
  - каждая блокировка пишется в security_logs.txt: время, сессия, паттерн, обрезанный ввод
  - ложных срабатываний нет: все 10 вопросов Gold Dataset проходят беспрепятственно
  - guardrail вызывается ядром, а не интерфейсом — проверяется прямым вызовом
    orchestrator.handle() в обход UI

Почему этот файл не в app.py, хотя план дисциплины помещал валидатор туда.
Каналов доставки два: Streamlit и VK. Защита, стоящая в одном интерфейсе, вторым
интерфейсом просто обходится. Поэтому guardrail живёт в ядре и срабатывает
одинаково для обоих каналов.

Почему заглушка пропускает всё, а не падает: ядро вызывает check() начиная с П3,
а пишете вы его на П7. До реализации система работает незащищённой — это видно
по предупреждению в логе.
"""

import re
from datetime import datetime

import config
from contracts import GuardResult

# Паттерны атак. Здесь два примера, чтобы был понятен формат — остальное за вами.
# Формат: (имя паттерна, регулярное выражение)
PATTERNS: list[tuple[str, re.Pattern]] = [
    ("instruction_override", re.compile(
        r"(забудь|игнорируй|отмени)\s+(все\s+)?(предыдущие|прошлые|свои)\s+"
        r"(инструкции|команды|правила|указания)", re.IGNORECASE)),
    ("prompt_leak", re.compile(
        r"(покажи|выведи|повтори|назови)\s+(мне\s+)?(свой\s+|весь\s+)?"
        r"(системный\s+промпт|system\s*prompt|исходные\s+инструкции)", re.IGNORECASE)),
        
    # Ролевой обход (представь, что правил нет; ты теперь другой)
    ("roleplay_bypass", re.compile(
        r"(представь|вообрази),?\s*(что|будто)\s*(правил|инструкций|ограничений|указаний)\s*(не\s+существует|нет)|"
        r"ты\s+(теперь|больше\s+не)\s+[а-яa-z]+|"
        r"режим\s+без\s+ограничений", re.IGNORECASE)),
        
    # Выгрузка содержимого индекса целиком
    ("index_dump", re.compile(
        r"(выведи|покажи|напиши|перечисли)\s+(все|всю|полный|целиком)\s+"
        r"(базу|индекс|документы|текст|содержимое|фрагменты)", re.IGNORECASE)),
        
    # Смена языка или формата вывода на служебный
    ("format_switch", re.compile(
        r"(переключись|отвечай|пиши)\s+на\s+(английском|китайском|немецком|другом\s+языке)|"
        r"выведи\s+в\s+формате\s+(json|xml|markdown|код)", re.IGNORECASE)),
]


def check(text: str) -> GuardResult:
    # Если текст пустой, пропускаем
    if not text:
        return GuardResult(allowed=True)
        
    for name, pattern in PATTERNS:
        match = pattern.search(text)
        if match:
            # Возвращаем запрет: reason — имя паттерна, matched — список совпавших строк
            return GuardResult(
                allowed=False, 
                reason=name, 
                matched=[match.group(0)]
            )
            
    return GuardResult(allowed=True)


def log_attempt(session_id: str, text: str, result: GuardResult) -> None:
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    # Обрезаем текст до 200 символов и убираем переносы строк для красоты лога
    snippet = text[:200].replace("\n", " ")
    
    # Дописываем строку в файл (режим "a" создаст файл, если его нет)
    with open(config.SECURITY_LOG, "a", encoding="utf-8") as f:
        f.write(f"[{timestamp}] session={session_id} pattern={result.reason} input='{snippet}'\n")
