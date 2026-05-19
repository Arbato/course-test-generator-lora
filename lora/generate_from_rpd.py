"""
Полный пайплайн: РПД (DOCX) -> тесты по выбранной теме.

Использование:
    # Показать список тем в РПД:
    python generate_from_rpd.py "<путь_к_РПД.docx>"

    # Сгенерировать N тестов по теме номер K (человеко-читаемый вывод):
    python generate_from_rpd.py "<путь_к_РПД.docx>" --topic K --count N

    # То же самое, но вывести чистый JSON в stdout (для пайпов и LMS):
    python generate_from_rpd.py "<путь_к_РПД.docx>" --topic K --count N --json

    # Сохранить JSON в файл:
    python generate_from_rpd.py "<путь_к_РПД.docx>" --topic K --count N --out tests.json
"""

import sys
import time
import json
import re
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent.parent / "scripts"  # path to parse_rpd.py
sys.path.insert(0, str(SCRIPTS_DIR))
from parse_rpd import parse_rpd  # noqa: E402

from mlx_lm import load, generate  # noqa: E402


MODEL_PATH = "mlx-community/Qwen2.5-7B-Instruct-4bit"
ADAPTER_PATH = str(Path(__file__).parent / "adapters")

# Системный промпт — точно как в обучающем датасете LoRA
SYSTEM_PROMPT = (
    "Ты — преподаватель университета, составляющий тестовые задания.\n\n"
    "ТРЕБОВАНИЯ:\n"
    "1. Ровно 4 варианта одинаковой длины. Верный ответ НЕ длиннее остальных.\n"
    "2. Дистракторы — реальные заблуждения студентов или антипаттерны, а не "
    "очевидная бессмыслица.\n"
    "3. ОБЯЗАТЕЛЬНО поле explanation с пояснением, почему правильный ответ верен.\n\n"
    'JSON формат:\n'
    '{"questions": [{"topic": "...", "text": "...", "options": '
    '[{"text": "...", "is_correct": false}, {"text": "...", "is_correct": true}, '
    '{"text": "...", "is_correct": false}, {"text": "...", "is_correct": false}], '
    '"explanation": "Пояснение почему ответ верен"}]}'
)


def build_user_prompt(discipline: str, topic_title: str, topic_content: str, count: int) -> str:
    """Формирует user-prompt в формате, на котором обучалась LoRA."""
    return (
        f"Сгенерируй {count} сложных тестовых задания(ий) на основе следующих данных. "
        f"Каждое задание должно рассматривать разные аспекты темы.\n\n"
        f"ДИСЦИПЛИНА: {discipline}\n"
        f"ТЕМА: {topic_title}\n"
        f"СОДЕРЖАНИЕ СИЛЛАБУСА: {topic_content}\n\n"
        f"Напиши вопросы, которые требуют от студента применить знания о "
        f"{topic_title} к конкретной ситуации.\n\n"
        f"Требования: варианты одной длины, дистракторы — реальные заблуждения, "
        f"пояснение объясняет почему верный ответ верен и почему дистракторы ошибочны."
    )


def parse_lora_json(text: str):
    """Толерантный парсер: снимает Markdown-обёртку и чистит управляющие символы."""
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\n?", "", text)
        text = re.sub(r"\n?```\s*$", "", text)
    try:
        return json.loads(text, strict=False)
    except json.JSONDecodeError:
        cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", text)
        try:
            return json.loads(cleaned, strict=False)
        except json.JSONDecodeError as e:
            print(f"\nНе удалось распарсить ответ как JSON: {e}\n")
            return None


def print_questions(parsed):
    if not parsed:
        return
    questions = parsed.get("questions", [])
    if not questions:
        return
    print()
    for i, q in enumerate(questions, 1):
        print(f"{i}. {q.get('text', '').strip()}")
        for j, opt in enumerate(q.get("options", []), 1):
            # На случай, если модель выдала "options": ["str", ...] (старый формат)
            if isinstance(opt, str):
                print(f"   {j})  {opt.strip()}")
                continue
            mark = "  правильный" if opt.get("is_correct") else "           "
            print(f"   {j}){mark}  {opt.get('text', '').strip()}")
        expl = (q.get("explanation") or "").strip()
        if expl:
            print(f"   Пояснение: {expl}")
        print()


def main():
    argv = sys.argv[1:]
    if not argv or argv[0] in ("-h", "--help"):
        print(__doc__)
        sys.exit(0)

    filepath = argv[0]
    if not Path(filepath).exists():
        print(f"Файл не найден: {filepath}")
        sys.exit(1)

    topic_num = None
    if "--topic" in argv:
        topic_num = str(argv[argv.index("--topic") + 1])

    count = 5
    if "--count" in argv:
        count = int(argv[argv.index("--count") + 1])

    json_only = "--json" in argv
    out_path = None
    if "--out" in argv:
        out_path = argv[argv.index("--out") + 1]

    # В режиме --json и --out служебные сообщения уводим в stderr,
    # чтобы stdout оставался чистым JSON для пайпа.
    def info(msg=""):
        if json_only:
            print(msg, file=sys.stderr)
        else:
            print(msg)

    rpd = parse_rpd(filepath)
    info(f"=== {rpd['discipline']} ===")
    info(f"Семестр {rpd['semester']}, часов: {rpd['total_hours']}, контроль: {rpd['control_type']}")

    if topic_num is None:
        info(f"\nТемы дисциплины ({len(rpd['topics'])}):\n")
        for t in rpd["topics"]:
            info(f"  {t['number']}. {t['title']}")
        info("\nЧтобы сгенерировать тесты, запустите:")
        info(f'  python {Path(__file__).name} "{filepath}" --topic <номер> --count <число>')
        sys.exit(0)

    selected = next((t for t in rpd["topics"] if str(t["number"]) == topic_num), None)
    if selected is None:
        info(f"\nТема №{topic_num} не найдена. Доступны:")
        for t in rpd["topics"]:
            info(f"  {t['number']}. {t['title']}")
        sys.exit(1)

    topic_title = selected["title"]
    topic_content = selected.get("content") or topic_title

    info(f"\nЗагружаю адаптированную модель из {ADAPTER_PATH}...")
    model, tokenizer = load(MODEL_PATH, adapter_path=ADAPTER_PATH)

    user_prompt = build_user_prompt(rpd["discipline"], topic_title, topic_content, count)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )

    info(f"Генерирую {count} тестов по теме №{topic_num} «{topic_title}»...\n")
    t0 = time.time()
    response = generate(model, tokenizer, prompt=prompt, max_tokens=6000)
    elapsed = time.time() - t0
    info(f"Готово за {elapsed:.1f} сек.")

    parsed = parse_lora_json(response)

    # Сохранение в файл — всегда чистый JSON
    if out_path:
        if parsed:
            Path(out_path).write_text(
                json.dumps(parsed, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            info(f"\nJSON сохранён в {out_path}")
        else:
            Path(out_path).write_text(response, encoding="utf-8")
            info(f"\nJSON распарсить не удалось — сырой ответ сохранён в {out_path}")

    # Вывод в stdout
    if json_only:
        if parsed:
            print(json.dumps(parsed, ensure_ascii=False, indent=2))
        else:
            print(response)
    else:
        if parsed and parsed.get("questions"):
            print_questions(parsed)
        else:
            print("\nСырой ответ модели:\n")
            print(response)


if __name__ == "__main__":
    main()
