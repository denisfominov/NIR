"""Куда уходят деньги компании: отчетность ФНС и выписка банка.

Полного открытого списка платежей компании нет. Отчет о движении денежных средств показывает их по направлениям: сколько
за год заплачено поставщикам, сотрудникам, банкам. Он лежит в ГИР БО (`bo.nalog.gov.ru`) без ключа у компаний, которые
не закрыли отчетность. Кому именно платит компания, лучше всех знает она сама, поэтому пользователь может загрузить
выписку своего банка в формате обмена с 1С (`1CClientBankExchange`), его выгружает любой интернет-банк. Файл не
сохраняется, из него берутся крупнейшие поставщики и покупатели и доли направлений. Платежи людям и предпринимателям в
профиль не попадают.

Направления платежей видит языковая модель, когда разбирает влияние новости. По долям сервис предлагает темы: у кого
проценты заметны на фоне выручки, тому важна ключевая ставка, у кого зарплата – рынок труда. Сами темы в профиль не
попадают: на dev они ленту значимо не улучшили (`data/labels/README.md`, 27.12), решает пользователь.
"""

import re
from collections import Counter
from datetime import date

import httpx

from backend.company.registry import BFO, HEADERS, Record, tidy

STATEMENT, BANK = "statement", "payments"
# строки отчета о движении денежных средств
LINES = {"поставщикам": "4121", "зарплата": "4122", "проценты": "4123", "налог на прибыль": "4124",
         "оборудование и стройка": "4221"}
TURNOVER, HOLDS = 0.25, 0.3                            # головная компания группы: выручка мала, активы – доли в других
YEARS = 2                                             # отчетность старше профиль не описывает
INTEREST, DEBT, WAGES = 0.03, 0.3, 0.2                # доля процентов и долга в выручке, зарплаты в платежах
SEEN = 0.01                                           # меньшая доля в тексте не упоминается
TOP, PART = 5, 0.03                                   # сколько контрагентов в профиле и какую долю оборота они занимают
KINDS = (("налоги", r"налог|\bенп\b|страхов\w+ взнос|пошлин|казначейств|\bуфк\b"),
         ("зарплата", r"заработн|зарплат|аванс сотр"),
         ("проценты и кредиты", r"процент|кредит|займ"), ("лизинг", r"лизинг"), ("аренда", r"аренд"))
MARK = "1CClientBankExchange"


class PaymentsError(RuntimeError):
    """Файл не прочитан, причина показывается пользователю."""


def _money(thousands: float) -> str:
    """«760,4 млрд ₽» из тысяч рублей."""
    size, name = (1e6, "млрд") if thousands >= 1e6 else (1e3, "млн")
    return f"{thousands / size:.1f} {name} ₽".replace(".", ",")


def statement(record: Record, http: httpx.Client | None = None) -> dict:
    """Строки последней отчетности: `year` и числа в тысячах рублей по кодам строк. Пустой словарь, если компании в ГИР
    БО нет или она закрыла отчетность."""
    if not record.url.startswith(BFO):
        return {}
    http = http or httpx.Client(headers=HEADERS, timeout=10)
    try:
        found = http.get(record.url.replace("/organizations-card/", "/nbo/organizations/") + "/bfo/")
        last = max((one for one in found.raise_for_status().json() if one.get("typeCorrections")),
                   key=lambda one: one["period"], default=None)
        if last is None or int(last["period"]) < date.today().year - YEARS:
            return {}
        parts = last["typeCorrections"][0]["correction"] or {}
    except (httpx.HTTPError, ValueError, KeyError, TypeError):
        return {}
    rows = {code.removeprefix("current"): value for name in ("balance", "financialResult", "fundsMovement")
            for code, value in (parts.get(name) or {}).items() if code.startswith("current") and value}
    return {"year": last["period"], **rows} if rows else {}


def money(rows: dict) -> tuple[str, list[dict]]:
    """Куда уходят деньги по строкам отчетности и какие темы из-за этого стоит добавить."""
    if not rows:
        return "", []
    revenue, debt = rows.get("2110", 0), rows.get("1410", 0) + rows.get("1510", 0)
    paid, earned, spent = rows.get("2330", 0), rows.get("2320", 0), rows.get("4120", 0)
    assets, topics, told = rows.get("1600", 0), [], []
    shell = revenue < TURNOVER * assets and rows.get("1170", 0) >= HOLDS * assets     # закупки идут через дочерние
    base = assets if shell else revenue
    debt = debt if debt >= SEEN * base else 0
    if spent and not shell:
        total = spent + rows.get("4221", 0)
        shares = {name: rows.get(code, 0) / total for name, code in LINES.items()}
        told.append("Платежи за " + rows["year"] + " год: " + ", ".join(
            f"{name} {share:.0%}" for name, share in sorted(shares.items(), key=lambda one: -one[1]) if share >= 0.02))
        if shares["зарплата"] >= WAGES:
            topics.append(("labor_market", f"зарплата – {shares['зарплата']:.0%} платежей за {rows['year']} год"))
    if debt:
        told.append(f"Долг головной компании {_money(debt)}" if shell else
                    f"Долг {_money(debt)} при выручке {_money(revenue)}")
    if debt >= DEBT * base > 0 or not shell and max(paid, earned) >= INTEREST * revenue > 0:
        flows = [f"{way} {_money(size)}" for way, size in (("к уплате", paid), ("к получению", earned))
                 if size >= SEEN * max(paid, earned)]
        flow = f"проценты {', '.join(flows)} за {rows['year']} год" if flows else ""
        topics.append(("key_rate", ", ".join(filter(None, (debt and f"долг {_money(debt)}", flow)))))
    return ". ".join(told) + "." if told else "", [{"key": key, "reason": reason, "source": STATEMENT}
                                                   for key, reason in topics]


def statement_source(record: Record, year: str) -> dict:
    return {"id": STATEMENT, "title": f"Отчетность за {year} год, ФНС", "url": record.url,
            "accessed": date.today().isoformat()}


def _documents(text: str) -> list[dict[str, str]]:
    """Платежи из файла обмена: строки «поле=значение» между «СекцияДокумент» и «КонецДокумента»."""
    return [dict(line.split("=", 1) for line in part.partition("КонецДокумента")[0].splitlines() if "=" in line)
            for part in text.split("СекцияДокумент=")[1:]]


def _kind(document: dict[str, str]) -> str:
    said = f"{document.get('НазначениеПлатежа', '')} {document.get('Получатель1', document.get('Получатель', ''))}"
    return next((name for name, words in KINDS if re.search(words, said, re.I)), "поставщикам")


def _partners(spent: Counter, what: str) -> list[dict]:
    """Крупнейшие контрагенты как факты профиля, с долей в обороте."""
    total = sum(spent.values())
    return [{"value": f"{name}, {amount / total:.0%} {what}", "source": BANK, "terms": [name]}
            for name, amount in spent.most_common(TOP) if amount >= PART * total]


def from_bank(content: bytes) -> dict:
    """Из выписки: `facts` – поставщики и покупатели, `purposes` – назначения платежей, `finance` – доли направлений,
    `offers` – темы, которые стоит добавить."""
    text = content.decode("utf-8-sig" if content.startswith(b"\xef\xbb\xbf") else "cp1251", "replace")
    if not text.startswith(MARK):
        raise PaymentsError("Это не файл обмена с 1С. В интернет-банке выберите выгрузку выписки «1С» (kl_to_1c.txt).")
    own = {line.partition("=")[2].strip() for line in text.partition("СекцияДокумент")[0].splitlines()
           if line.startswith("РасчСчет=")}
    spent, suppliers, customers, purposes = Counter(), Counter(), Counter(), []
    for one in _documents(text):
        amount = float(one.get("Сумма", "0").replace(",", ".") or 0)
        out = one.get("ПлательщикСчет", "").strip() in own
        side = "Получатель" if out else "Плательщик"
        if one.get(f"{side}Счет", "").strip() in own:                     # перевод между своими счетами
            continue
        kind = _kind(one) if out else ""
        name = tidy(re.sub(r"^ИНН \d+\s*", "", one.get(f"{side}1") or one.get(side, "")).strip())
        if out:
            spent[kind] += amount
        if name and len(one.get(f"{side}ИНН", "").strip()) == 10 and kind in ("", "поставщикам", "лизинг", "аренда"):
            (suppliers if out else customers)[name] += amount              # 12 цифр ИНН – человек или предприниматель
            purposes += [one.get("НазначениеПлатежа", "")] if out else []
    if not spent and not customers:
        raise PaymentsError("В выписке нет платежей.")
    total = sum(spent.values()) or 1
    shares = {name: amount / total for name, amount in spent.most_common()}
    wages, credit = shares.get("зарплата", 0), shares.get("проценты и кредиты", 0) + shares.get("лизинг", 0)
    offers = [("labor_market", f"зарплата – {wages:.0%} платежей")] if wages >= WAGES else []
    offers += [("key_rate", f"проценты, кредиты и лизинг – {credit:.0%} платежей")] if credit >= INTEREST else []
    told = ", ".join(f"{name} {share:.0%}" for name, share in shares.items() if share >= 0.02)
    return {"facts": {"suppliers": _partners(suppliers, "закупок"), "customers": _partners(customers, "поступлений")},
            "purposes": "\n".join(purposes), "finance": f"Платежи по выписке банка: {told}." if told else "",
            "offers": [{"key": key, "reason": reason, "source": BANK} for key, reason in offers]}


def bank_source() -> dict:
    return {"id": BANK, "title": "Выписка банка", "url": None, "accessed": date.today().isoformat()}
