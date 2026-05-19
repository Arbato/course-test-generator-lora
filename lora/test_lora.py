"""
Тест LoRA-модели: генерация 5-8 вопросов на несколько тем.
Использует те же system/user prompts, на которых модель обучалась.
"""

import json
import re
import sys
import time
from pathlib import Path
from mlx_lm import load, generate


def parse_lora_json(text):
    """Толерантный парсер: чистит control characters, которые модель иногда
    вставляет в текст пояснений и ломает stict-парсинг."""
    # Сначала пробуем как есть
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    # Толерантный режим: strict=False разрешает \t, \n внутри строк
    try:
        return json.loads(text, strict=False)
    except json.JSONDecodeError:
        pass
    # Последний шанс: убрать все непечатаемые control characters,
    # кроме разрешённых \n \t \r
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", text)
    return json.loads(cleaned, strict=False)

MODEL_PATH = "mlx-community/Qwen2.5-7B-Instruct-4bit"
# Путь к адаптеру относительно самого скрипта — работает из любой папки
ADAPTER_PATH = str(Path(__file__).parent / "adapters")

SYSTEM_PROMPT = (
    "Ты — преподаватель университета, составляющий тестовые задания.\n\n"
    "ТРЕБОВАНИЯ:\n"
    "1. Ровно 4 варианта одинаковой длины. Верный ответ НЕ длиннее остальных.\n"
    "2. Дистракторы — реальные заблуждения студентов или антипаттерны, "
    "а не очевидная бессмыслица.\n"
    "3. ОБЯЗАТЕЛЬНО поле explanation с пояснением, почему правильный ответ верен.\n\n"
    "JSON формат:\n"
    '{"questions": [{"topic": "...", "text": "...", '
    '"options": [{"text": "...", "is_correct": false}, '
    '{"text": "...", "is_correct": true}, '
    '{"text": "...", "is_correct": false}, '
    '{"text": "...", "is_correct": false}], '
    '"explanation": "Пояснение почему ответ верен"}]}'
)


def build_user_prompt(discipline, topic, content, n):
    return (
        f"Сгенерируй {n} сложных тестовых задания(ий) на основе следующих данных. "
        f"Каждое задание должно рассматривать разные аспекты темы.\n\n"
        f"ДИСЦИПЛИНА: {discipline}\n"
        f"ТЕМА: {topic}\n"
        f"СОДЕРЖАНИЕ СИЛЛАБУСА: {content}\n\n"
        f"Напиши вопросы, которые требуют от студента применить знания о "
        f"{topic} к конкретной ситуации.\n\n"
        f"Требования: варианты одной длины, дистракторы — реальные заблуждения, "
        f"пояснение объясняет почему верный ответ верен и почему дистракторы ошибочны."
    )


TOPICS = [
    {
        "discipline": "Машинное обучение",
        "topic": "Переобучение и регуляризация",
        "content": "Переобучение (overfitting), недообучение (underfitting). "
                   "Bias-variance trade-off. L1/L2 регуляризация. Dropout. "
                   "Early stopping. Cross-validation.",
        "n": 6,
    },
    {
        "discipline": "Компьютерные сети",
        "topic": "Модель TCP/IP и маршрутизация",
        "content": "Уровни TCP/IP. Различия TCP и UDP. IP-адресация и маски подсети. "
                   "Маршрутизация, статические vs динамические протоколы (RIP, OSPF, BGP). "
                   "NAT, таблицы маршрутизации.",
        "n": 5,
    },
    {
        "discipline": "Программная инженерия",
        "topic": "Принципы SOLID",
        "content": "SRP (Single Responsibility), OCP (Open/Closed), "
                   "LSP (Liskov Substitution), ISP (Interface Segregation), "
                   "DIP (Dependency Inversion). Примеры нарушений и рефакторинг.",
        "n": 5,
    },
]


def print_questions(response, label, elapsed):
    print(f"\n{'='*70}")
    print(f"  {label}  ({elapsed:.1f} сек)")
    print(f"{'='*70}\n")

    if not response or not response.strip():
        print("⚠ Пустой ответ")
        return

    try:
        data = parse_lora_json(response)
    except json.JSONDecodeError as e:
        print(f"⚠ JSON не распарсился: {e}")
        print(response[:1500])
        return

    questions = data.get("questions", [])
    if not questions:
        print("⚠ Нет поля 'questions':")
        print(response[:1500])
        return

    for i, q in enumerate(questions, 1):
        print(f"{i}. {q.get('text', '???')}")
        for j, opt in enumerate(q.get("options", [])):
            if isinstance(opt, dict):
                text = opt.get("text", "???")
                is_correct = opt.get("is_correct", False)
            else:
                text = opt
                is_correct = j == q.get("answer", -1)
            marker = "✓" if is_correct else " "
            print(f"   {marker} {j+1}) {text}")
        if q.get("explanation"):
            print(f"   💡 {q['explanation']}")
        print()


def main():
    print("Загружаю LoRA-модель...\n")
    model, tokenizer = load(MODEL_PATH, adapter_path=ADAPTER_PATH)

    for t in TOPICS:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_user_prompt(
                t["discipline"], t["topic"], t["content"], t["n"]
            )},
        ]
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

        label = f"{t['discipline']} / {t['topic']}  ({t['n']} вопросов)"
        t0 = time.time()
        response = generate(model, tokenizer, prompt=prompt, max_tokens=6000)
        elapsed = time.time() - t0

        print_questions(response, label, elapsed)


if __name__ == "__main__":
    main()
