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

# ленты на английском: их заголовки и анонсы переводятся на русский (`backend/news/translate.py`)
ENGLISH = {"eu_council", "bbc", "cnbc", "oilprice", "scmp", "cgtn", "et"}

# названия изданий для ленты: в базе остается `name` из ленты, по нему записи уже сохранены и закэшированы ответы модели
TITLES = {"cbr": "Банк России", "interfax": "Интерфакс", "tass": "ТАСС", "prime": "ПРАЙМ", "kommersant": "Коммерсантъ",
          "vedomosti": "Ведомости", "rbc": "РБК", "rg": "Российская газета", "izvestia": "Известия", "finam": "Финам",
          "banki": "Банки.ру", "retail": "Retail.ru", "lenta": "Лента.ру", "gazeta": "Газета.ру", "kursiv": "Курсив",
          "belta": "БелТА", "gazetauz": "Газета.уз", "eu_council": "Совет ЕС", "bbc": "BBC", "cnbc": "CNBC",
          "oilprice": "OilPrice", "scmp": "South China Morning Post", "cgtn": "CGTN", "et": "Economic Times"}


def safe_url(url: str) -> str:
    """Ссылка на статью из ленты для страницы: только http и https. Ссылку `javascript:` из чужой RSS-ленты браузер
    выполнил бы при нажатии."""
    return url if str(url).lower().startswith(("http://", "https://")) else ""
