"""Очистка текста лент: разметка HTML, служебные символы, лишние пробелы, повтор заголовка в анонсе."""

import html
import re

TAG = re.compile(r"<[^>]+>")
BLOCK_TAG = re.compile(r"</?(p|br|div|li|h[1-6])\b[^>]*>", re.I)
SCRIPT = re.compile(r"<(script|style)\b.*?</\1>", re.I | re.S)
SPACES = re.compile(r"[ \t\u00a0\u200b]+")
BREAKS = re.compile(r"\s*\n\s*")
BEFORE_PUNCT = re.compile(r" +([,.;:!?)»])")


def clean_text(value):
    if not value:
        return ""
    text = SCRIPT.sub(" ", value)
    text = BLOCK_TAG.sub("\n", text)
    text = TAG.sub(" ", text)
    text = html.unescape(html.unescape(text))
    text = SPACES.sub(" ", text)
    text = BREAKS.sub("\n", text)
    text = BEFORE_PUNCT.sub(r"\1", text)
    return text.strip()


def clean_item(item):
    title = clean_text(item["title"]).replace("\n", " ")
    summary = clean_text(item["summary"])
    body = clean_text(item["body"])
    if summary == title:
        summary = ""
    if body == summary:
        body = ""
    return {**item, "title": title, "summary": summary, "body": body, "has_text": bool(summary or body)}


def clean_all(items):
    """Новости с очищенным текстом. Без заголовка новость бесполезна и отбрасывается."""
    return [item for item in map(clean_item, items) if item["title"]]
