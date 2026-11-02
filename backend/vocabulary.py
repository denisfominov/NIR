import json
from functools import lru_cache
from pathlib import Path

VOCABULARY_FILE = Path(__file__).resolve().parent / "vocabulary.json"
SECTIONS = ("industries", "topics", "countries", "regions")


@lru_cache(maxsize=1)
def load():
    return json.loads(VOCABULARY_FILE.read_text(encoding="utf-8"))
