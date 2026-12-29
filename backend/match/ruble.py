"""Новости об изменении курса рубля: чем они обернутся для компании, решает правило по профилю, а не модель.

В таких новостях модель путает стороны, хотя ответ следует из профиля: кто продает за валюту, выигрывает от слабого
рубля, кто за нее закупает – от крепкого. Куда изменился курс, видно по заголовку. Если в нем прогноз или курсы разных
валют разошлись, а также если роль компании в профиле не подтверждена, новость, как и остальные, разбирает модель.
"""

import re

from backend.company.schema import USUAL, CompanyProfile
from backend.match.links import profile_facts

UP = (r"(?:вырос(?:ла|ли)?|раст[уе]т|подн(?:ял|има)\w*|повы(?:сил|шает)\w*|подорожал\w*|дорожа(?:ет|ют)|"
      r"укрепи[лв]\w*|укрепля\w+|устремил\w* вверх|стал выше)")
DOWN = (r"(?:(?:сни|пони)(?:зил|жает)\w*|опус(?:тил|кает)\w*|упал\w*|пада(?:ет|ют)|подешевел\w*|дешеве(?:ет|ют)|"
        r"ослаб(?:ел)?|ослабева(?:ет|ют)|устремил\w* вниз|стал ниже)")
BANK = r"(?:ЦБ(?: РФ| России)?|Центробанк|Банк России)"
MONEY = r"(?:доллар|евро|юан|(?:\w+ ){0,2}валют)\w*"
# (что изменилось, знак для валюты): рубль и валюта движутся в разные стороны
MOVES = [(rf"\bрубль (?:[^ .,:]+ ){{0,3}}?(?:({UP})|({DOWN}))\b", -1),
         (rf"\b{BANK} (?-i:[а-я]+ )?(?:({UP})|({DOWN})) (?:официальны[йе] )?курсы? {MONEY}", 1),
         (rf"\bкурсы? {MONEY} (?:[^ .,:]+ ){{0,5}}?(?:({UP})|({DOWN}))\b", 1),
         (rf"\b(?:доллар|евро|юань) (?:[^ .,:]+ ){{0,3}}?(?:({UP})|({DOWN}))\b", 1)]
MOVES = [(re.compile(pattern, re.IGNORECASE), sign) for pattern, sign in MOVES]
RUBLE = re.compile(rf"\bрубл|^{BANK} |официальн\w+ курс", re.IGNORECASE)
UNSURE = re.compile(r"прогноз|ожида|мо(?:же|гу)т|буд[еу]т|станет|если|почему|аналитик|эксперт|\bриск|\bно\b|\?|цифров|"
                    r"бел[ао]рус|казахстан|узбекистан|киргиз|турц|украин", re.IGNORECASE)
# (роль, знак): сторона, почему и что можно сделать
EFFECTS = {("sells", 1): ("gain", "Валютная выручка в рублях растет, а рублевые затраты остаются прежними",
                          "Договориться с банком о фиксации курса для ближайших валютных поступлений"),
           ("sells", -1): ("loss", "Валютная выручка в рублях уменьшается, а рублевые затраты остаются прежними",
                           "Пересчитать рублевую рентабельность экспортных заказов и цены новых контрактов"),
           ("buys", 1): ("loss", "Закупки за валюту обходятся в рублях дороже",
                         "Пересчитать цены на товары с импортной частью и сроки ближайших закупок"),
           ("buys", -1): ("gain", "Закупки за валюту обходятся в рублях дешевле",
                          "Перенести на более ранний срок закупки и платежи в валюте")}
ROLES = {"sells": ("продает за валюту", "доля валютной выручки и условия ее защиты от курса"),
         "buys": ("закупает за валюту", "валюта контрактов и даты ближайших платежей")}


def move(title: str) -> tuple[int, str]:
    """1 – валюта подорожала, рубль ослаб, -1 – наоборот, и слова заголовка об этом. 0 – из заголовка это не ясно."""
    if not RUBLE.search(title) or UNSURE.search(title):
        return 0, ""
    found = [(sign if words[1] else -sign, words[0]) for pattern, sign in MOVES for words in pattern.finditer(title)]
    return found[0] if len({sign for sign, _ in found}) == 1 else (0, "")


def role(company: CompanyProfile) -> str:
    """sells – получает валютную выручку, buys – закупает за валюту, пусто – по профилю не ясно. Темы, которые сервис
    поставил по отрасли, не учитываются: среди фармацевтов есть и экспортеры, и импортеры."""
    known = {topic.key for topic in company.topics if topic.reason != USUAL}
    if "fx" not in known:
        return ""
    if "export" in known or any(key.startswith("commodities:") for key in known):
        return "sells"
    return "buys" if "foreign_trade" in known else ""


def effect(company: CompanyProfile, item) -> dict | None:
    """Разбор влияния в том же виде, что у модели, или None, если правило не подходит."""
    (way, quote), part = move(item.get("title", "")), role(company)
    if not way or not part:
        return None
    side, how, step = EFFECTS[part, way]
    does, check = ROLES[part]
    fact = next(fact.text for fact in profile_facts(company) if fact.key == "fx")
    condition = f"рубль останется {'слабым' if way > 0 else 'крепким'} до расчетов"
    return {"kind": "opportunity" if side == "gain" else "risk", "gain": None, "loss": None,
            "sense": f"Рубль {'ослаб' if way > 0 else 'укрепился'}, компания {does}",
            side: {"how": how, "if": condition, "quote": quote, "fact": fact},
            "strength": 1, "term": "месяцы", "check": check, "type": "цены и курсы", "dropped": 0,
            "do": [{"side": side, "what": step}]}
