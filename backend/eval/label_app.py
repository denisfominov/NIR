"""Страница разметки: профиль компании слева, новость справа, оценка клавишами 0–3.

    uv run uvicorn backend.eval.label_app:app --port 8010

Страница берет следующую неразмеченную пару из `data/labels/<набор>/<компания>.csv`, текст новости – из локальной
базы. Какой метод нашел новость, не показывается.
"""

from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from backend import icons
from backend.company.load import load_profiles
from backend.config import REPO_ROOT
from backend.eval import judge, labels
from backend.eval.slice import read_manifest, week_of
from backend.news.sources import safe_url
from backend.news.store import connect

LABELS = REPO_ROOT / "data" / "labels"
SLICES = REPO_ROOT / "data" / "slices"
PAGE = Path(__file__).with_name("label_page.html")

app = FastAPI(title="Разметка новостей")


class Grade(BaseModel):
    set: str
    company: str
    news_id: str
    grade: int = Field(ge=0, le=3)
    note: str = ""


def _file(set_name: str, company: str) -> Path:
    path = LABELS / set_name / f"{company}.csv"
    if path.parent.parent != LABELS or not path.exists():
        raise HTTPException(404, "нет такого файла разметки")
    return path


def _company_card(company) -> dict:
    facts = lambda group: [fact.value for fact in group]  # noqa: E731
    return {"id": company.id, "name": company.name, "description": company.description, "okved": company.okved,
            "region": company.region, "products": facts(company.products), "inputs": facts(company.inputs),
            "markets": facts(company.markets), "customers": facts(company.customers),
            "suppliers": facts(company.suppliers), "countries": company.countries,
            "topics": [topic.reason for topic in company.topics]}


def _week(set_name: str, published: str) -> str:
    """Неделя ленты, в которую попала новость: оценка дается для этой недели."""
    path = SLICES / f"{set_name.split('-')[0]}.json"
    if not path.exists():
        return ""
    manifest = read_manifest(path)
    found = week_of(published, datetime.fromisoformat(manifest["start"]), datetime.fromisoformat(manifest["end"]))
    return f"{found[0]:%d.%m}–{found[1]:%d.%m}" if found else ""


icons.add_routes(app)


@app.get("/", response_class=HTMLResponse)
def page():
    return PAGE.read_text(encoding="utf-8")


@app.get("/api/progress")
def progress():
    result = []
    for path in sorted(LABELS.glob("*/*.csv")):
        if path.parent.with_name(path.parent.name + "-check").exists():
            continue  # набор размечен судьей, человек размечает только выборку проверки
        rows = labels.read_rows(path)
        result.append({"set": path.parent.name, "company": path.stem, "total": len(rows),
                       "done": sum(1 for row in rows if row["grade"] != "")})
    return result


@app.get("/api/next")
def next_pair(set: str, company: str):
    rows = labels.read_rows(_file(set, company))
    todo = [row for row in rows if row["grade"] == ""]
    profile = load_profiles()[company]
    if not todo:
        return {"company": _company_card(profile), "news": None, "left": 0, "total": len(rows)}
    news_id = todo[0]["news_id"]
    row = judge.load_news(connect(), news_id)
    if row is None:
        raise HTTPException(404, f"новости {news_id} нет в локальной базе")
    news = {key: row[key] for key in ("id", "source", "url", "title", "summary", "body", "published_at")}
    news["url"] = safe_url(news["url"])
    news["original"] = row.get("title_original", "")
    news["week"] = _week(set, row["published_at"] or row["fetched_at"])
    return {"company": _company_card(profile), "news": news, "left": len(todo), "total": len(rows)}


@app.post("/api/label")
def save(grade: Grade):
    labels.set_label(_file(grade.set, grade.company), grade.news_id, grade.grade, grade.note)
    return {"ok": True}
