"""Страницы сервиса: скрипт обращается только к тем элементам, которые есть на его странице."""
import re

import pytest

from backend.main import PAGES

SCRIPTS = {"index.html": ["index.js"], "feed.html": ["feed.js", "digest.js", "notify.js", "seen.js"],
           "company.html": ["company.js"], "help.html": ["help.js"]}


@pytest.mark.parametrize("page", SCRIPTS)
def test_every_element_of_the_script_is_on_the_page(page):
    scripts = [(PAGES / name).read_text(encoding="utf-8") for name in SCRIPTS[page]]
    # элемент стоит в разметке страницы или скрипт сам его рисует
    drawn = "".join([(PAGES / page).read_text(encoding="utf-8"), *scripts])
    made = set(re.findall(r"""\bid=["']([\w-]+)["']""", drawn))
    asked = {name for text in scripts for name in re.findall(r"""\$\(["']([\w-]+)["']\)""", text)}
    assert asked and asked <= made, asked - made
