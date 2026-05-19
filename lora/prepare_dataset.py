"""
Конвертер dataset.jsonl → data_qwen/train.jsonl + valid.jsonl для Qwen 2.5.

Отличие от prepare_dataset.py — использует ChatML-формат Qwen
вместо Llama 3.1 chat template.

Использование:
    python prepare_dataset_qwen.py
"""

import json
import os
import random

DATASET_PATH = os.path.join(os.path.dirname(__file__), "..", "dataset.jsonl")
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "data")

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


def load_dataset(path):
    examples = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                examples.append(json.loads(line))
    return examples


def build_user_prompt(ex):
    n = len(ex["questions"])
    return (
        f"Сгенерируй {n} сложных тестовых задания(ий) на основе следующих данных. "
        f"Каждое задание должно рассматривать разные аспекты темы.\n\n"
        f"ДИСЦИПЛИНА: {ex['discipline']}\n"
        f"ТЕМА: {ex['topic']}\n"
        f"СОДЕРЖАНИЕ СИЛЛАБУСА: {ex['content']}\n\n"
        f"Напиши вопросы, которые требуют от студента применить знания о "
        f"{ex['topic']} к конкретной ситуации.\n\n"
        f"Требования: варианты одной длины, дистракторы — реальные заблуждения, "
        f"пояснение объясняет почему верный ответ верен и почему дистракторы ошибочны."
    )


def build_assistant_response(ex):
    output = {"questions": []}
    for q in ex["questions"]:
        options = []
        for i, opt_text in enumerate(q["options"]):
            options.append({"text": opt_text, "is_correct": i == q["answer"]})
        item = {"topic": ex["topic"], "text": q["text"], "options": options}
        if q.get("explanation"):
            item["explanation"] = q["explanation"]
        output["questions"].append(item)
    return json.dumps(output, ensure_ascii=False)


def format_qwen_chatml(system, user, assistant):
    """Qwen 2.5 ChatML format"""
    return (
        f"<|im_start|>system\n{system}<|im_end|>\n"
        f"<|im_start|>user\n{user}<|im_end|>\n"
        f"<|im_start|>assistant\n{assistant}<|im_end|>"
    )


def convert(path, output_dir, train_ratio=0.8):
    examples = load_dataset(path)

    random.seed(42)
    shuffled = examples.copy()
    random.shuffle(shuffled)

    split_idx = max(1, int(len(shuffled) * train_ratio))
    train_data = shuffled[:split_idx]
    valid_data = shuffled[split_idx:] if split_idx < len(shuffled) else shuffled[-1:]

    os.makedirs(output_dir, exist_ok=True)

    train_path = os.path.join(output_dir, "train.jsonl")
    with open(train_path, "w", encoding="utf-8") as f:
        for ex in train_data:
            text = format_qwen_chatml(
                SYSTEM_PROMPT,
                build_user_prompt(ex),
                build_assistant_response(ex),
            )
            f.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")

    valid_path = os.path.join(output_dir, "valid.jsonl")
    with open(valid_path, "w", encoding="utf-8") as f:
        for ex in valid_data:
            text = format_qwen_chatml(
                SYSTEM_PROMPT,
                build_user_prompt(ex),
                build_assistant_response(ex),
            )
            f.write(json.dumps({"text": text}, ensure_ascii=False) + "\n")

    print(f"Конвертация (Qwen ChatML) завершена:")
    print(f"  train: {len(train_data)} записей → {train_path}")
    print(f"  valid: {len(valid_data)} записей → {valid_path}")


if __name__ == "__main__":
    convert(DATASET_PATH, OUTPUT_DIR)
