"""Дайджест ленты в Word: заголовок, издание и дата, связь с компанией и, если пользователь ее запросил, оценка влияния.

Содержимое собирает страница из того, что пользователь видит в ленте (с ее фильтром и сортировкой), сервер только
оформляет документ. Тот же текст страница копирует в буфер обмена как HTML, чтобы вставить в письмо или в Word.
"""
import re
from datetime import datetime, timezone
from io import BytesIO
from typing import Annotated

from docx import Document
from docx.opc.constants import RELATIONSHIP_TYPE
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt, RGBColor
from pydantic import AfterValidator, BaseModel, Field

KINDS = {"risk": "Риск", "opportunity": "Возможность", "info": "К сведению"}

# управляющие символы изредка приходят в заголовках лент, документ Word с ними не открывается
BROKEN = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\ud800-\udfff\ufffe\uffff]")
Text = Annotated[str, AfterValidator(lambda text: BROKEN.sub("", text))]


class Impact(BaseModel):
    kind: Text
    effect: Text
    action: Text = ""


class Entry(BaseModel):
    title: Text
    url: Text = Field(pattern=r"^(https?://.*)?$")   # пустая, если лента прислала ссылку не на http(s)
    source: Text
    published_at: datetime = Field(ge=datetime(2000, 1, 1, tzinfo=timezone.utc))
    reasons: list[Text] = Field([], max_length=100)      # с чем в профиле связана новость
    impact: Impact | None = None


class Digest(BaseModel):
    company: Text
    period: Text
    entries: list[Entry] = Field(max_length=100)


def _link(paragraph, text: str, url: str) -> None:
    """Ссылка в Word: у python-docx для нее нет готового метода."""
    rel = paragraph.part.relate_to(url, RELATIONSHIP_TYPE.HYPERLINK, is_external=True)
    link, run, props = OxmlElement("w:hyperlink"), OxmlElement("w:r"), OxmlElement("w:rPr")
    link.set(qn("r:id"), rel)
    for tag, value in (("w:color", "0B5870"), ("w:u", "single"), ("w:b", None)):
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


def _blank(title: str):
    """Пустой документ. В шаблоне python-docx заголовок синий и другим шрифтом, автор – «python-docx», а год создания –
    2013: дайджест пересылают, поэтому все это заменяется."""
    document = Document()
    for name, size in (("Normal", 11), ("Heading 1", 14)):
        style = document.styles[name]
        style.element.get_or_add_rPr().get_or_add_rFonts().attrib.clear()        # шрифт темы важнее указанного в стиле
        style.font.name, style.font.size, style.font.color.rgb = "Arial", Pt(size), RGBColor(0, 0, 0)
    about = document.core_properties
    about.title, about.author, about.comments = title, "", ""
    about.created = about.modified = datetime.now(timezone.utc)
    document.add_heading(title, level=1)
    return document


def to_docx(digest: Digest) -> bytes:
    document = _blank(f"Новости для компании {digest.company}")
    document.add_paragraph(f"{digest.period}. Новостей: {len(digest.entries)}.")
    for number, entry in enumerate(digest.entries, 1):
        title = document.add_paragraph(f"{number}. ")
        if entry.url:
            _link(title, entry.title, entry.url)
        else:
            title.add_run(entry.title).bold = True
        when = entry.published_at.astimezone().strftime("%d.%m.%Y %H:%M")
        reasons = f". Связь: {', '.join(entry.reasons)}" if entry.reasons else ""
        meta = document.add_paragraph().add_run(f"{entry.source}, {when}{reasons}")
        meta.font.size, meta.font.color.rgb = Pt(9), RGBColor(0x66, 0x6C, 0x72)
        if entry.impact:
            text = document.add_paragraph()
            text.add_run(f"{KINDS.get(entry.impact.kind, entry.impact.kind)}. ").bold = True
            text.add_run(entry.impact.effect)
            if entry.impact.action:
                text.add_run(" Что сделать: ").bold = True
                text.add_run(entry.impact.action)
    if any(entry.impact for entry in digest.entries):
        note = document.add_paragraph().add_run("Оценки влияния написаны языковой моделью, цитаты в их основании "
                                                "сверены с новостями.")
        note.font.size = Pt(9)
    buffer = BytesIO()
    document.save(buffer)
    return buffer.getvalue()


