"""Новостные ленты: адрес, страна и признак официального источника."""

SOURCES = [
    {"id": "cbr", "name": "Bank of Russia", "url": "https://www.cbr.ru/rss/eventrss", "country": "RU",
     "official": True},
    {"id": "interfax", "name": "Interfax", "url": "https://www.interfax.ru/rss.asp", "country": "RU"},
    {"id": "tass", "name": "TASS", "url": "https://tass.ru/rss/v2.xml", "country": "RU"},
    {"id": "prime", "name": "PRIME", "url": "https://1prime.ru/export/rss2/index.xml", "country": "RU"},
    {"id": "kommersant", "name": "Kommersant", "url": "https://www.kommersant.ru/RSS/news.xml", "country": "RU"},
    {"id": "vedomosti", "name": "Vedomosti", "url": "https://www.vedomosti.ru/rss/news", "country": "RU"},
    {"id": "rbc", "name": "RBC", "url": "https://rssexport.rbc.ru/rbcnews/news/30/full.rss", "country": "RU"},
    {"id": "rg", "name": "Rossiyskaya Gazeta", "url": "https://rg.ru/xml/index.xml", "country": "RU"},
    {"id": "izvestia", "name": "Izvestia", "url": "https://iz.ru/xml/rss/all.xml", "country": "RU"},
    {"id": "finam", "name": "Finam", "url": "https://www.finam.ru/analysis/conews/rsspoint/", "country": "RU"},
    {"id": "banki", "name": "Banki.ru", "url": "https://www.banki.ru/xml/news.rss", "country": "RU"},
    {"id": "retail", "name": "Retail.ru", "url": "https://www.retail.ru/rss/news/", "country": "RU"},
    {"id": "lenta", "name": "Lenta.ru", "url": "https://lenta.ru/rss/news/economics", "country": "RU"},
    {"id": "gazeta", "name": "Gazeta.ru", "url": "https://www.gazeta.ru/export/rss/business.xml", "country": "RU"},
    {"id": "kursiv", "name": "Kursiv", "url": "https://kz.kursiv.media/feed/", "country": "KZ"},
    {"id": "belta", "name": "BelTA", "url": "https://www.belta.by/rss/all", "country": "BY"},
    {"id": "gazetauz", "name": "Gazeta.uz", "url": "https://www.gazeta.uz/ru/rss/", "country": "UZ"},
    # зарубежные ленты на английском: санкции, сырье и решения других стран часто сначала появляются там
    {"id": "eu_council", "name": "Council of the EU", "url": "https://www.consilium.europa.eu/en/rss/pressreleases.ashx",
     "country": "EU", "official": True},
    {"id": "bbc", "name": "BBC Business", "url": "https://feeds.bbci.co.uk/news/business/rss.xml", "country": "GB"},
    {"id": "cnbc", "name": "CNBC", "url": "https://www.cnbc.com/id/10001147/device/rss/rss.html", "country": "US"},
    {"id": "oilprice", "name": "OilPrice", "url": "https://oilprice.com/rss/main", "country": "US"},
    {"id": "scmp", "name": "South China Morning Post", "url": "https://www.scmp.com/rss/92/feed", "country": "HK"},
    {"id": "cgtn", "name": "CGTN Business", "url": "https://www.cgtn.com/subscribe/rss/section/business.xml",
     "country": "CN"},
    {"id": "et", "name": "Economic Times", "url": "https://economictimes.indiatimes.com/rssfeedsdefault.cms",
     "country": "IN"},
]
# ведомства и отраслевые издания добавлены 24.12.2026 для сервиса, в срезах эксперимента новостей из них нет
INDUSTRY = [
    {"id": "minpromtorg", "name": "Minpromtorg", "url": "https://minpromtorg.gov.ru/rss", "country": "RU",
     "official": True},
    {"id": "minenergo", "name": "Minenergo", "url": "https://minenergo.gov.ru/rss/", "country": "RU",
     "official": True},
    {"id": "soyuzmash", "name": "SoyuzMash", "url": "https://soyuzmash.ru/rss/", "country": "RU"},
    {"id": "sdelanounas", "name": "Sdelano u nas", "url": "https://sdelanounas.ru/index/rss/", "country": "RU"},
    {"id": "dprom", "name": "Dprom.online", "url": "https://dprom.online/feed/", "country": "RU"},
    {"id": "stroygaz", "name": "Stroygaz", "url": "https://stroygaz.ru/rss/", "country": "RU"},
    {"id": "pharmvestnik", "name": "Pharmvestnik", "url": "https://pharmvestnik.ru/rss.xml", "country": "RU"},
    {"id": "vademec", "name": "Vademecum", "url": "https://vademec.ru/rss/", "country": "RU"},
    {"id": "cnews", "name": "CNews", "url": "https://www.cnews.ru/inc/rss/news.xml", "country": "RU"},
    {"id": "comnews", "name": "ComNews", "url": "https://www.comnews.ru/rss", "country": "RU"},
    {"id": "antimalware", "name": "Anti-Malware", "url": "https://www.anti-malware.ru/news/feed", "country": "RU"},
    {"id": "aviation21", "name": "Aviation21", "url": "https://aviation21.ru/feed/", "country": "RU"},
    {"id": "paluba", "name": "Paluba.Media", "url": "https://paluba.media/feed", "country": "RU"},
    {"id": "seanews", "name": "SeaNews", "url": "https://seanews.ru/feed/", "country": "RU"},
    {"id": "agbz", "name": "AgBZ", "url": "https://agbz.ru/rss/", "country": "RU"},
    {"id": "specagro", "name": "Specagro", "url": "https://specagro.ru/rss.xml", "country": "RU"},
    {"id": "dairynews", "name": "DairyNews", "url": "https://dairynews.today/rss/", "country": "RU"},
    {"id": "newretail", "name": "New Retail", "url": "https://new-retail.ru/rss/", "country": "RU"},
]
# robots.txt этих сайтов запрещает читать их ленты, с 29.12.2026 они не собираются. Прежние новости остаются в базе
CLOSED = {"dprom", "dairynews"}
SOURCES += [source for source in INDUSTRY if source["id"] not in CLOSED]

# ленты на английском: их заголовки и анонсы переводятся на русский (`backend/news/translate.py`)
ENGLISH = {"eu_council", "bbc", "cnbc", "oilprice", "scmp", "cgtn", "et", "dairynews"}

# названия изданий для ленты: в базе остается `name` из ленты, по нему записи уже сохранены и закэшированы ответы модели
TITLES = {"cbr": "Банк России", "interfax": "Интерфакс", "tass": "ТАСС", "prime": "ПРАЙМ", "kommersant": "Коммерсантъ",
          "vedomosti": "Ведомости", "rbc": "РБК", "rg": "Российская газета", "izvestia": "Известия", "finam": "Финам",
          "banki": "Банки.ру", "retail": "Retail.ru", "lenta": "Лента.ру", "gazeta": "Газета.ру", "kursiv": "Курсив",
          "belta": "БелТА", "gazetauz": "Газета.уз", "eu_council": "Совет ЕС", "bbc": "BBC", "cnbc": "CNBC",
          "oilprice": "OilPrice", "scmp": "South China Morning Post", "cgtn": "CGTN", "et": "Economic Times",
          "minpromtorg": "Минпромторг", "minenergo": "Минэнерго",
          "soyuzmash": "СоюзМаш", "sdelanounas": "Сделано у нас", "dprom": "Добывающая промышленность",
          "stroygaz": "Строительная газета", "pharmvestnik": "Фармацевтический вестник", "vademec": "Vademecum",
          "cnews": "CNews", "comnews": "ComNews", "antimalware": "Anti-Malware", "aviation21": "Авиация России",
          "paluba": "Paluba.Media", "seanews": "SeaNews", "agbz": "Аграрный бизнес", "specagro": "Спецагро",
          "dairynews": "DairyNews", "newretail": "New Retail"}


COUNTRIES = {"RU": "Россия", "KZ": "Казахстан", "BY": "Беларусь", "UZ": "Узбекистан", "EU": "Евросоюз",
             "GB": "Великобритания", "US": "США", "HK": "Гонконг", "CN": "Китай", "IN": "Индия"}


def origin(item) -> str:
    """Издание и его страна в скобках, для вопроса модели. О событиях у себя дома издание пишет «совет директоров
    сохранил ставку» и страну не называет."""
    known = [TITLES.get(item.get("source_id")), COUNTRIES.get(item.get("country"))]
    return f" ({', '.join(filter(None, known))})" if any(known) else ""


def safe_url(url: str) -> str:
    """Ссылка на статью из ленты для страницы: только http и https. Ссылку `javascript:` из чужой RSS-ленты браузер
    выполнил бы при нажатии."""
    return url if str(url).lower().startswith(("http://", "https://")) else ""
