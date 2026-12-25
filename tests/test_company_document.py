"""Годовой отчет в PDF: выбор страниц."""
from types import SimpleNamespace

from backend.company import document

FILLER = "Совет директоров провел заседание и утвердил повестку. " * 20
USEFUL = "Основное сырье – зерно, поставщики и покупатели продукции работают на экспорт. " * 20


def pretend(monkeypatch, texts):
    pages = [SimpleNamespace(extract_text=lambda text=text: text) for text in texts]
    monkeypatch.setattr(document, "PdfReader", lambda file: SimpleNamespace(pages=pages))


def test_pages_about_the_business_are_chosen(monkeypatch):
    pretend(monkeypatch, [FILLER, USEFUL, "Сырье 3", FILLER, USEFUL])      # «Сырье 3» – строка оглавления
    text, numbers, total = document.excerpt(b"")
    assert (numbers, total) == ([2, 5], 5) and "зерно" in text and "повестку" not in text
