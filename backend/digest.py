"""Дайджест ленты в Word: заголовок, издание и дата, уровень связи и, если пользователь ее запросил, оценка влияния.

Содержимое собирает страница из того, что пользователь видит в ленте (с ее фильтром и сортировкой), сервер только
оформляет документ. Тот же текст страница копирует в буфер обмена как HTML, чтобы вставить в письмо или в Word.
"""
from datetime import datetime
from io import BytesIO

from docx import Document
from docx.opc.constants import RELATIONSHIP_TYPE
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt, RGBColor
from pydantic import BaseModel, Field

KINDS = {"risk": "Риск", "opportunity": "Возможность", "info": "К сведению"}
LEVELS = {"company": "компания в новости", "business": "продукты и рынки", "industry": "отрасль и темы",
          "other": "найдена моделью M5"}


class Impact(BaseModel):
    kind: str
    effect: str
    action: str = ""


class Entry(BaseModel):
    title: str
    url: str = Field(pattern=r"^(https?://.*)?$")   # пустая, если лента прислала ссылку не на http(s)
    source: str
    published_at: str
    level: str
    impact: Impact | None = None


class Digest(BaseModel):
    company: str
    period: str
    entries: list[Entry] = Field(max_length=100)


def _link(paragraph, text: str, url: str) -> None:
    """Ссылка в Word: у python-docx для нее нет готового метода."""
    rel = paragraph.part.relate_to(url, RELATIONSHIP_TYPE.HYPERLINK, is_external=True)
    link, run, props = OxmlElement("w:hyperlink"), OxmlElement("w:r"), OxmlElement("w:rPr")
    link.set(qn("r:id"), rel)
    for tag, value in (("w:color", "1D4ED8"), ("w:u", "single"), ("w:b", None)):
        element = OxmlElement(tag)
        if value:
            element.set(qn("w:val"), value)
        props.append(element)
    text_element = OxmlElement("w:t")
    text_element.text = text
    run.append(props)
    run.append(text_element)
    link.append(run)
    paragraph._p.append(link)


def to_docx(digest: Digest) -> bytes:
    document = Document()
    document.styles["Normal"].font.name = "Arial"
    document.styles["Normal"].font.size = Pt(11)
    document.add_heading(f"Новости для компании {digest.company}", level=1)
    document.add_paragraph(f"{digest.period}. Новостей: {len(digest.entries)}.")
    for number, entry in enumerate(digest.entries, 1):
        title = document.add_paragraph(f"{number}. ")
        if entry.url:
            _link(title, entry.title, entry.url)
        else:
            title.add_run(entry.title).bold = True
        when = datetime.fromisoformat(entry.published_at).astimezone().strftime("%d.%m.%Y %H:%M")
        meta = document.add_paragraph().add_run(f"{entry.source} · {when} · {LEVELS.get(entry.level, entry.level)}")
        meta.font.size, meta.font.color.rgb = Pt(9), RGBColor(0x64, 0x74, 0x8B)
        if entry.impact:
            text = document.add_paragraph()
            text.add_run(f"{KINDS.get(entry.impact.kind, entry.impact.kind)}. ").bold = True
            text.add_run(entry.impact.effect)
            if entry.impact.action:
                text.add_run(" Что сделать: ").bold = True
                text.add_run(entry.impact.action)
    note = document.add_paragraph().add_run("Оценки влияния написаны языковой моделью и сверены с цитатой из новости.")
    note.font.size = Pt(9)
    buffer = BytesIO()
    document.save(buffer)
    return buffer.getvalue()
