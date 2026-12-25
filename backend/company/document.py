"""Годовой отчет компании в PDF: страницы, где сказано о продукции, сырье, покупателях и рынках.

В отчете бывает больше двухсот страниц, а модель читает одну часть текста почти минуту. Поэтому берутся страницы, на
которых больше разных слов о закупках и продажах, а не весь документ. Факты из них проверяются так же, как с сайта.
"""

from datetime import date
from io import BytesIO

from pypdf import PdfReader

SOURCE = "report"
MAX_BYTES = 60_000_000
MAX_PAGES = 400
CHARS = 10_000                                        # две части для модели, как у сайта
PAGE_CHARS = 2500                                     # чтобы в текст попали хотя бы четыре страницы
ABOUT = ("сырь", "поставщик", "закупк", "покупател", "потребител", "клиент", "рынки сбыта", "рынков сбыта", "экспорт",
         "ассортимент", "продукци", "доля рынка", "себестоимост", "конкурент", "география", "производствен")


class DocumentError(RuntimeError):
    """Документ не прочитан, причина показывается пользователю."""


def _score(text: str) -> int:
    """Сколько разных слов о закупках и продажах есть на странице. Оглавление и таблицы отсекает длина текста."""
    words = text.lower()
    return sum(word in words for word in ABOUT) if len(words) > 600 else 0


def excerpt(content: bytes) -> tuple[str, list[int], int]:
    """Текст выбранных страниц, их номера и число страниц в документе."""
    if len(content) > MAX_BYTES:
        raise DocumentError(f"Файл больше {MAX_BYTES // 1_000_000} МБ.")
    try:
        pages = PdfReader(BytesIO(content)).pages
        texts = [" ".join((page.extract_text() or "").split()) for page in pages[:MAX_PAGES]]
    except Exception as error:                        # на поврежденных файлах pypdf падает с самыми разными ошибками
        raise DocumentError("Файл не прочитан. Нужен PDF без пароля.") from error
    if sum(map(len, texts)) < 100:
        raise DocumentError("В файле нет текста: похоже, это отсканированные страницы.")
    best = sorted(range(len(texts)), key=lambda number: (-_score(texts[number]), number))[:CHARS // PAGE_CHARS]
    chosen = sorted(number for number in best if _score(texts[number])) or list(range(min(4, len(texts))))
    return "\n".join(texts[number][:PAGE_CHARS] for number in chosen), [number + 1 for number in chosen], len(pages)


def source(title: str) -> dict:
    """Запись для списка источников профиля. Ссылки нет: файл остается у пользователя."""
    return {"id": SOURCE, "title": title.strip() or "Годовой отчет", "url": None, "accessed": date.today().isoformat()}
