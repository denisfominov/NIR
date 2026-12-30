import json

import pytest

from backend import vocabulary
from backend.company import intro, wiki
from backend.llm.client import LLMUnavailable

KNOWN = {"title": "Ладога", "about": "«Ладога» — российская компания, производит крепкий алкоголь: водку и настойки.",
         "spheres": [], "products": ["водка"]}


def model(monkeypatch, answer):
    class Answering:
        def chat(self, messages):
            assert "Описание: «Ладога»" in messages[1]["content"]
            if isinstance(answer, Exception):
                raise answer
            return json.dumps(answer, ensure_ascii=False)

    monkeypatch.setattr(intro, "make_client", lambda **settings: Answering())


def test_every_industry_is_explained_to_the_model():
    names = [entry["name"].lower().replace("ё", "е") for entry in vocabulary.load()["industries"].values()]
    assert intro.NAMES == names


def test_model_names_the_industry_and_products(monkeypatch):
    """Слова «алкоголь» в списке нет, и отрасль оставалась пустой. Товар, которого нет в описании, не берется."""
    assert wiki.sphere(KNOWN) == ""
    model(monkeypatch, {"industry": "Продукты питания", "products": ["водка", "настойки", "виски"]})
    found = intro.read(KNOWN)
    assert wiki.sphere(found) == "01" and found["products"] == ["водка", "настойки"]


@pytest.mark.parametrize("answer", [{"industry": "космос"}, {"industry": ""}, {"products": "водка"},
                                    LLMUnavailable("выключена")])
def test_words_remain_without_a_clear_answer(monkeypatch, answer):
    model(monkeypatch, answer)
    found = intro.read(KNOWN | {"about": "«Ладога» — российская сеть супермаркетов."})
    assert wiki.sphere(found) == "47" and found["products"] == ["водка"]


@pytest.mark.parametrize("product, count", [("книги", 1), ("замки", 1), ("электронные книги", 0), ("журналы", 0)])
def test_product_may_be_a_part_of_another_word(product, count):
    about = "Книготорговое предприятие, также производит системы замков."
    assert len(intro.checked(json.dumps({"products": [product]}), about)["products"]) == count


def test_nothing_is_asked_without_an_article(monkeypatch):
    model(monkeypatch, AssertionError("модель спрошена"))
    assert intro.read({}) == {}
