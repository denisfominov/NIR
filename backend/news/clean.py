"""Очистка текста лент: разметка HTML, служебные символы, лишние пробелы, повтор заголовка в анонсе."""

import html
import re

TAG = re.compile(r"<[^>]+>")
LEFT = re.compile(r"</?[a-z][^<>]*(>|$)", re.I)       # тег, который был экранирован или обрезан вместе с анонсом
BLOCK_TAG = re.compile(r"</?(p|br|div|li|h[1-6])\b[^>]*>", re.I)
SCRIPT = re.compile(r"<(script|style)\b.*?</\1>", re.I | re.S)
SPACES = re.compile(r"[ \t\u00a0\u200b\u2009\u202f]+")
# мягкий перенос и другие невидимые знаки внутри слова, ударение; дефис без переноса – обычный: иначе «Санкт‑Петербург»
# становится двумя словами
UNSEEN = {ord(sign): None for sign in "\u00ad\u200c\u200d\u2060\ufeff\u0301"} | {0x2011: "-"}
BREAKS = re.compile(r"\s*\n\s*")
PROMO = re.compile(r"^Оставайтесь на связи с РБК.*$", re.M)             # стоит под каждой статьей в ленте РБК
BEFORE_PUNCT = re.compile(r" +([,.;:!?)»])")


def clean_text(value):
    if not value:
        return ""
    text = SCRIPT.sub(" ", value.translate(UNSEEN))
    text = BLOCK_TAG.sub("\n", text)
    text = TAG.sub(" ", text)
    text = LEFT.sub(" ", html.unescape(html.unescape(text)).translate(UNSEEN))
    text = SPACES.sub(" ", text)
    text = BREAKS.sub("\n", text)
    text = BEFORE_PUNCT.sub(r"\1", text)
    return text.strip()


def clean_item(item):
    title = clean_text(item["title"]).replace("\n", " ").removesuffix(f" | {item.get('source')}")
    summary = clean_text(item["summary"])
    body = PROMO.sub("", clean_text(item["body"])).strip()
    if summary == title:
        summary = ""
    if body == summary:
        body = ""
    return {**item, "title": title, "summary": summary, "body": body, "has_text": bool(summary or body)}


def clean_all(items):
    """Новости с очищенным текстом. Без заголовка новость бесполезна и отбрасывается."""
    return [item for item in map(clean_item, items) if item["title"]]
