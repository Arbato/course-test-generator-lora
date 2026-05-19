"""
Парсер РПД (DOCX) → структурированные данные → промпт для LLM

Использование:
    python parse_rpd.py <путь_к_файлу.docx>
    python parse_rpd.py <путь_к_файлу.docx> --generate
"""

import json
import sys
import os
from dataclasses import dataclass, asdict
from docx import Document


@dataclass
class Topic:
    """Раздел/тема из РПД"""
    number: str
    title: str
    content: str
    lecture_hours: str
    lab_hours: str
    practice_hours: str
    self_study_hours: str
    total_hours: str
    assessment: str  # форма контроля


@dataclass
class RPDData:
    """Данные, извлечённые из РПД"""
    discipline_name: str
    semester: str
    total_hours: str
    control_type: str  # экзамен / зачёт
    topics: list  # список Topic
    knowledge: str
    skills: str
    competencies: str


def find_table_by_header(doc: Document, header_keywords: list[str]) -> any:
    """Ищет таблицу, в первой строке которой есть все указанные ключевые слова"""
    for table in doc.tables:
        if not table.rows:
            continue
        first_row_text = " ".join(
            cell.text.strip().lower() for cell in table.rows[0].cells
        )
        if all(kw.lower() in first_row_text for kw in header_keywords):
            return table
    return None


def parse_discipline_name(doc: Document) -> str:
    """Извлекает название дисциплины из параграфов"""
    found_header = False
    for p in doc.paragraphs:
        text = p.text.strip()
        if "РАБОЧАЯ ПРОГРАММА ДИСЦИПЛИНЫ" in text:
            found_header = True
            continue
        if found_header and text and len(text) > 2:
            return text
    return "Неизвестная дисциплина"


def parse_general_info(doc: Document) -> dict:
    """Извлекает общую информацию: семестр, часы, вид контроля"""
    table = find_table_by_header(doc, ["трудоемкость", "семестр"])
    if not table or len(table.rows) < 3:
        return {"semester": "", "total_hours": "", "control_type": ""}

    # Данные обычно в 3-й строке (индекс 2)
    data_row = table.rows[2]
    cells = [cell.text.strip() for cell in data_row.cells]

    return {
        "total_hours": cells[1] if len(cells) > 1 else "",
        "semester": cells[2] if len(cells) > 2 else "",
        "control_type": cells[3] if len(cells) > 3 else "",
    }


def parse_knowledge_skills(doc: Document) -> dict:
    """Извлекает знания, умения, навыки"""
    table = find_table_by_header(doc, ["знания", "умения", "навыки"])
    if not table or len(table.rows) < 2:
        return {"knowledge": "", "skills": "", "competencies": ""}

    row = table.rows[1]
    cells = [cell.text.strip() for cell in row.cells]
    return {
        "knowledge": cells[0] if len(cells) > 0 else "",
        "skills": cells[1] if len(cells) > 1 else "",
        "competencies": cells[2] if len(cells) > 2 else "",
    }


def parse_thematic_plan(doc: Document) -> list[dict]:
    """Извлекает тематический план: разделы и часы"""
    table = find_table_by_header(doc, ["наименование", "раздела дисциплины"])
    if not table:
        return []

    topics = []
    # Пропускаем заголовки (обычно 2-3 строки) и строки-разделители семестров
    for row in table.rows[2:]:
        cells = [cell.text.strip() for cell in row.cells]
        # Пропускаем строки-разделители ("1 семестр", "Итого")
        if not cells[0] or cells[0].lower().startswith(("семестр", "итого", "1 семестр", "2 семестр")):
            continue
        # Пропускаем строки где номер раздела не число
        try:
            int(cells[0])
        except ValueError:
            continue

        topics.append({
            "number": cells[0],
            "title": cells[1] if len(cells) > 1 else "",
            "lecture_hours": cells[3] if len(cells) > 3 else "0",
            "lab_hours": cells[4] if len(cells) > 4 else "0",
            "practice_hours": cells[5] if len(cells) > 5 else "0",
            "self_study_hours": cells[7] if len(cells) > 7 else "0",
            "total_hours": cells[8] if len(cells) > 8 else "0",
        })

    return topics


def parse_topic_contents(doc: Document) -> dict:
    """Извлекает содержание разделов (текстовое описание каждой темы)"""
    table = find_table_by_header(doc, ["наименование раздела", "содержание"])
    if not table:
        return {}

    contents = {}
    for row in table.rows[1:]:
        cells = [cell.text.strip() for cell in row.cells]
        if len(cells) >= 3 and cells[0]:
            try:
                int(cells[0])
                contents[cells[0]] = {
                    "title": cells[1],
                    "content": cells[2],
                }
            except ValueError:
                continue

    return contents


def parse_assessments(doc: Document) -> dict:
    """Извлекает оценочные средства по разделам"""
    table = find_table_by_header(doc, ["наименование раздела", "оценочные"])
    if not table:
        return {}

    assessments = {}
    for row in table.rows[1:]:
        cells = [cell.text.strip() for cell in row.cells]
        if len(cells) >= 4 and cells[0]:
            try:
                int(cells[0])
                assessments[cells[0]] = {
                    "title": cells[1],
                    "assessment_name": cells[2],
                    "assessment_type": cells[3],
                }
            except ValueError:
                continue

    return assessments


def parse_rpd(filepath: str) -> dict:
    """Основная функция: парсит РПД и возвращает структурированные данные"""
    doc = Document(filepath)

    discipline = parse_discipline_name(doc)
    general = parse_general_info(doc)
    knowledge = parse_knowledge_skills(doc)
    topics = parse_thematic_plan(doc)
    contents = parse_topic_contents(doc)
    assessments = parse_assessments(doc)

    # Обогащаем темы содержанием и оценочными средствами
    for topic in topics:
        num = topic["number"]
        if num in contents:
            topic["content"] = contents[num]["content"]
        else:
            topic["content"] = ""

        if num in assessments:
            topic["assessment"] = assessments[num]["assessment_type"]
        else:
            topic["assessment"] = ""

    return {
        "discipline": discipline,
        "semester": general["semester"],
        "total_hours": general["total_hours"],
        "control_type": general["control_type"],
        "knowledge": knowledge["knowledge"],
        "skills": knowledge["skills"],
        "competencies": knowledge["competencies"],
        "topics": topics,
    }


def build_prompt(rpd_data: dict, topic_number: str = None, question_count: int = 5) -> str:
    """Формирует промпт для LLM на основе данных РПД"""

    # Если указан конкретный раздел — генерируем по нему
    if topic_number:
        topic = next((t for t in rpd_data["topics"] if t["number"] == topic_number), None)
        if not topic:
            return f"Раздел {topic_number} не найден"
        topics_for_prompt = [topic]
    else:
        topics_for_prompt = rpd_data["topics"]

    topics_text = ""
    for t in topics_for_prompt:
        topics_text += f"\nРаздел {t['number']}: {t['title']}\n"
        if t.get("content"):
            topics_text += f"Содержание: {t['content']}\n"
        topics_text += f"Лекции: {t['lecture_hours']} ч., Лаб.: {t['lab_hours']} ч.\n"

    prompt = f"""Ты — преподаватель университета. Сгенерируй тестовые задания по дисциплине.

ДИСЦИПЛИНА: {rpd_data['discipline']}

ТРЕБУЕМЫЕ ЗНАНИЯ: {rpd_data['knowledge']}

ТЕМЫ ДЛЯ ГЕНЕРАЦИИ ТЕСТОВ:
{topics_text}

ТРЕБОВАНИЯ:
- Сгенерируй {question_count} вопросов
- Каждый вопрос должен иметь 4 варианта ответа
- Ровно один вариант должен быть правильным
- Вопросы должны проверять понимание, а не запоминание
- Уровень сложности: университетский курс бакалавриата
- Вопросы должны быть на русском языке

ФОРМАТ ОТВЕТА (строго JSON):
{{
  "questions": [
    {{
      "topic": "Название раздела",
      "text": "Текст вопроса",
      "options": ["Вариант A", "Вариант B", "Вариант C", "Вариант D"],
      "correctIndex": 0,
      "explanation": "Краткое пояснение правильного ответа"
    }}
  ]
}}

Верни ТОЛЬКО JSON, без markdown и пояснений."""

    return prompt


# ===== CLI =====

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Использование: python parse_rpd.py <файл.docx> [--generate] [--topic N] [--count N]")
        sys.exit(1)

    filepath = sys.argv[1]
    if not os.path.exists(filepath):
        print(f"Файл не найден: {filepath}")
        sys.exit(1)

    # Парсим РПД
    rpd_data = parse_rpd(filepath)

    # Выводим результат
    print(f"=== {rpd_data['discipline']} ===")
    print(f"Семестр: {rpd_data['semester']}, Часы: {rpd_data['total_hours']}, Контроль: {rpd_data['control_type']}")
    print(f"\nРазделы ({len(rpd_data['topics'])}):")
    for t in rpd_data["topics"]:
        content_preview = t.get("content", "")[:60] + "..." if t.get("content") else "(нет содержания)"
        print(f"  {t['number']}. {t['title']}")
        print(f"     Лекции: {t['lecture_hours']}ч, Лаб: {t['lab_hours']}ч | {content_preview}")
        if t.get("assessment"):
            print(f"     Контроль: {t['assessment']}")

    # Генерация промпта
    if "--generate" in sys.argv:
        topic_num = None
        if "--topic" in sys.argv:
            idx = sys.argv.index("--topic")
            topic_num = sys.argv[idx + 1] if idx + 1 < len(sys.argv) else None

        count = 5
        if "--count" in sys.argv:
            idx = sys.argv.index("--count")
            count = int(sys.argv[idx + 1]) if idx + 1 < len(sys.argv) else 5

        prompt = build_prompt(rpd_data, topic_number=topic_num, question_count=count)
        print("\n" + "=" * 60)
        print("СГЕНЕРИРОВАННЫЙ ПРОМПТ:")
        print("=" * 60)
        print(prompt)

    # Сохранение в JSON
    if "--json" in sys.argv:
        output_path = filepath.replace(".docx", "_parsed.json")
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(rpd_data, f, ensure_ascii=False, indent=2)
        print(f"\nСохранено в {output_path}")
