from backend.match.text import PhraseMatcher, ambiguous, inside


def test_common_word_names_count_only_as_proper_names():
    assert ambiguous("Победа") and ambiguous("ПИК") and not ambiguous("Северсталь") and not ambiguous("Интер РАО")
    names = PhraseMatcher({"name": ["Победа", "ПИК"]}, strict=["Победа", "ПИК"])
    assert names.find("Авиакомпания «Победа» открыла рейсы") == {"name": ["победа"]}
    assert names.find("Пассажиры авиакомпании Победа недовольны") == {"name": ["победа"]}
    assert names.find("Хоккеисты отметили победу") == {}
    assert names.find("Победа сборной в финале") == {}           # начало предложения без кавычек
    assert names.find("Девелопер ПИК снизил цены") == {"name": ["пик"]}
    assert names.find("Пик продаж пришелся на декабрь") == {}


def test_site_address_is_not_a_company_name():
    matcher = PhraseMatcher({"name": ["Лента"]}, strict=["Лента"])
    assert matcher.find("Об этом пишет «Лента.ру»") == {}
    assert matcher.find("Сеть «Лента» открыла гипермаркет") == {"name": ["лента"]}


def test_phrase_inside_a_sentence_keeps_names():
    assert inside("Ставка останется высокой") == "ставка останется высокой" and inside("В 2027 году") == "в 2027 году"
    for text in ("ЦБ снизит ставку", "Россия введет пошлины", "X5 откроет магазины", "2027 год", ""):
        assert inside(text) == text
    assert inside("Лента откроет магазины") == "лента откроет магазины"
    assert inside("Лента откроет магазины", name="Лента") == "Лента откроет магазины"


def test_model_name_in_latin_letters_finds_the_russian_spelling():
    """«MC-21» из Викиданных записан латиницей и не находил ни одной новости о МС-21."""
    matcher = PhraseMatcher({"plane": ["MC-21"], "car": ["CX-5"]})
    assert set(matcher.find("Первый МС-21 передали авиакомпании")) == {"plane"}
    assert set(matcher.find("Самолет MC-21 и кроссовер CX-5")) == {"plane", "car"}
