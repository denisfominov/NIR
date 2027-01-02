"""Куда уходят деньги компании: отчетность ФНС и выписка банка."""
from datetime import date

import httpx
import pytest

from backend.company import payments
from backend.company.registry import BFO, Record
from backend.match import impact
from tests.test_feed_api import COMPANY, client  # noqa: F401 – client подключается как фикстура

ROWS = {"year": "2025", "1600": 9_000_000, "2110": 10_000_000, "1510": 1_000_000, "2330": 400_000, "4120": 9_000_000,
        "4121": 6_300_000, "4122": 2_250_000, "4123": 360_000, "4221": 1_000_000}
OWN, THEIRS = "40702810000000000001", "40702810000000000002"


def document(side: str, name: str, inn: str, amount: str, purpose: str) -> str:
    payer, receiver = (OWN, THEIRS) if side == "Получатель" else (THEIRS, OWN)
    return (f"СекцияДокумент=Платежное поручение\nСумма={amount}\nПлательщикСчет={payer}\nПолучательСчет={receiver}\n"
            f"{side}ИНН={inn}\n{side}1={name}\nНазначениеПлатежа={purpose}\nКонецДокумента\n")


def bank(*documents: str) -> bytes:
    return (f"1CClientBankExchange\nРасчСчет={OWN}\n{''.join(documents)}КонецФайла").encode("cp1251")


STATEMENT = bank(
    document("Получатель", 'ООО "АММИАК ТРЕЙД"', "7701234567", "600.00", "Оплата за аммиак по договору 15"),
    document("Получатель", "ИВАНОВ ИВАН ИВАНОВИЧ", "770123456789", "250.00", "Заработная плата за ноябрь"),
    document("Получатель", 'ПАО "БАНК"', "7707654321", "150.00", "Погашение процентов по кредиту"),
    document("Плательщик", 'АО "АГРОСОЮЗ"', "7709999999", "2000.00", "Оплата удобрений"))


def test_last_statement_is_read():
    old = {"period": "2015", "typeCorrections": [{"correction": {"financialResult": {"current2110": 1}}}]}
    last = {"period": str(date.today().year - 1), "typeCorrections": [{"correction": {
        "balance": {"current1600": 7, "previous1600": 5},
        "financialResult": {"current2110": 3}, "fundsMovement": None}}]}
    record = Record("5904038293", "ООО СТАН", "", True, url=f"{BFO}/organizations-card/7")

    def read(years):
        def answer(request):
            assert request.url.path == "/nbo/organizations/7/bfo/"
            return httpx.Response(200, json=years)
        return payments.statement(record, httpx.Client(transport=httpx.MockTransport(answer)))
    assert read([old, last]) == {"year": last["period"], "1600": 7, "2110": 3}
    assert read([old]) == {} and read([]) == {}                       # старая или закрытая отчетность
    assert read([last | {"typeCorrections": [{"correction": None}]}]) == {}
    assert payments.statement(Record("5904038293", "ООО СТАН", "", True)) == {}


def test_statement_tells_where_the_money_goes():
    text, offers = payments.money(ROWS)
    assert text == ("Платежи за 2025 год: поставщикам 63%, зарплата 22%, оборудование и стройка 10%, проценты 4%. "
                    "Долг 1,0 млрд ₽ при выручке 10,0 млрд ₽.")
    assert [one["key"] for one in offers] == ["labor_market", "key_rate"]
    assert payments.money(ROWS | {"2330": 200_000, "4122": 900_000})[1] == []         # проценты 2% выручки, долг 10%


def test_head_company_of_a_group_shows_only_debt():
    """У нее закупки идут через дочерние компании, и доли платежей обманули бы."""
    text, offers = payments.money(ROWS | {"2110": 500_000, "1170": 5_000_000, "1510": 4_000_000})
    assert text == "Долг головной компании 4,0 млрд ₽." and [one["key"] for one in offers] == ["key_rate"]


def test_negligible_debt_and_interest_are_not_mentioned():
    rows = ROWS | {"1410": 0, "1510": 300, "2320": 900_000, "2330": 0, "4122": 900_000}
    text, offers = payments.money(rows)
    assert "Долг" not in text
    assert [one["reason"] for one in offers] == ["проценты к получению 900,0 млн ₽ за 2025 год"]


def test_bank_file_gives_partners_but_not_people(client):  # noqa: F811
    found = client.post("/api/payments", params={"okved": "20.15"}, content=STATEMENT,
                        headers={"Content-Type": "text/plain"}).json()
    assert [fact["value"] for fact in found["facts"]["suppliers"]] == ["Аммиак Трейд, 100% закупок"]
    assert [fact["terms"] for fact in found["facts"]["customers"]] == [["Агросоюз"]]
    assert found["finance"] == "Платежи по выписке банка: поставщикам 60%, зарплата 25%, проценты и кредиты 15%."
    assert {one["key"] for one in found["offers"]} == {"labor_market", "key_rate"}
    assert "ИВАНОВ" not in str(found).upper()


@pytest.mark.parametrize("content", [b"%PDF-1.7", bank(), b""])
def test_other_file_is_refused(client, content):  # noqa: F811
    assert client.post("/api/payments", content=content, headers={"Content-Type": "text/plain"}).status_code == 422


def test_money_is_a_fact_for_the_analysis():
    company = COMPANY.model_copy(update={"finance": "Долг 1,0 млрд ₽ при выручке 10,0 млрд ₽."})
    item = {"title": "ЦБ повысил ставку", "source": "TASS"}
    assert "f1 – деньги: Долг 1,0 млрд ₽" in impact.messages(company, item, "ЦБ повысил ставку")[1]["content"]
    assert "деньги" not in impact.messages(COMPANY, item, "ЦБ повысил ставку")[1]["content"]
