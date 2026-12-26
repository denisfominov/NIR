"""Годовой отчет в PDF: выбор страниц, понятные отказы, факты со ссылкой на отчет."""
import json
from io import BytesIO
from types import SimpleNamespace

import pytest
from pypdf import PdfWriter

from backend.company import document
from backend.service import companies
from tests.test_feed_api import client  # noqa: F401 – client подключается как фикстура

FILLER = "Совет директоров провел заседание и утвердил повестку. " * 20
USEFUL = "Основное сырье – зерно, поставщики и покупатели продукции работают на экспорт. " * 20


def scanned() -> bytes:
    """Настоящий PDF с пустой страницей: текста в нем нет, как в отсканированном документе."""
    writer, file = PdfWriter(), BytesIO()
    writer.add_blank_page(100, 100)
    writer.write(file)
    return file.getvalue()


def pretend(monkeypatch, texts):
    pages = [SimpleNamespace(extract_text=lambda text=text: text) for text in texts]
    monkeypatch.setattr(document, "PdfReader", lambda file: SimpleNamespace(pages=pages))


def test_pages_about_the_business_are_chosen(monkeypatch):
    pretend(monkeypatch, [FILLER, USEFUL, "Сырье 3", FILLER, USEFUL])      # «Сырье 3» – строка оглавления
    text, numbers, total = document.excerpt(b"")
    assert (numbers, total) == ([2, 5], 5) and "зерно" in text and "повестку" not in text


@pytest.mark.parametrize("content, reason", [(b"not a pdf", "без пароля"), (scanned(), "отсканированные")])
def test_unreadable_file_gets_a_reason(client, content, reason):  # noqa: F811
    answer = client.post("/api/document", content=content, headers={"Content-Type": "application/pdf"})
    assert answer.status_code == 422 and reason in answer.json()["detail"]


def test_facts_refer_to_the_report(client, monkeypatch):  # noqa: F811
    model = SimpleNamespace(chat=lambda messages: json.dumps(
        {"inputs": [{"value": "зерно", "terms": ["зерно"], "quote": "Основное сырье – зерно"},
                    {"value": "сахар", "terms": ["сахар"], "quote": "сахар закупается"}]}))
    monkeypatch.setattr(companies, "make_client", lambda **settings: model)
    found = client.post("/api/site", json={"name": "Полюс", "report": USEFUL, "report_title": "Отчет.pdf"}).json()
    assert [fact["value"] for fact in found["facts"]["inputs"]] == ["зерно"] and found["dropped"] == 1
    assert found["facts"]["inputs"][0]["source"] == found["sources"][0]["id"] == "report"
    assert found["sources"][0]["title"] == "Отчет.pdf"
