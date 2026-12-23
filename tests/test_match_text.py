from backend.match.text import PhraseMatcher, ambiguous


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
