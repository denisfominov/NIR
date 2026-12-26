import json

import httpx
import numpy as np
import pytest

from backend.config import Settings
from backend.llm.client import LLMUnavailable
from backend.match.dense import CachedEmbedder, DenseRanker, HttpEmbedder, make_embedder, profile_text
from tests.test_baselines import ITEMS, NOW, company  # noqa: F401

# словарь игрушечной модели: вектор текста – сколько раз в нем встречаются эти основы слов
STEMS = ["прокат", "стал", "ставк", "цех"]


class Words:
    model = "words"

    def __init__(self):
        self.texts = []

    def embed(self, texts):
        self.texts += texts
        return [np.array([text.lower().count(stem) for stem in STEMS], dtype=np.float32) for text in texts]


def test_profile_text_lists_facts(company):  # noqa: F811
    text = profile_text(company)
    assert text.startswith("Тестсталь. Производитель стального проката")
    assert "Продукты: горячекатаный прокат" in text


def test_ranks_by_similarity_without_future(company):  # noqa: F811
    ranked = DenseRanker(Words())(company, ITEMS, NOW, k=10)
    assert ranked[0] == "steel"
    assert "future" not in ranked
    # в новостях о ставке и об акциях нет слов профиля: близость 0, выше более свежая
    assert ranked == ["steel", "name", "rate", "alias"]


def test_cache_keeps_vectors_between_runs(tmp_path):
    words = Words()
    first = CachedEmbedder(words, tmp_path / "cache.db").embed(["прокат", "прокат", "сталь"])
    assert words.texts == ["прокат", "сталь"]
    embedder = CachedEmbedder(words, tmp_path / "cache.db")
    assert [vector is None for vector in embedder.known(["цех", "сталь"])] == [True, False]
    again = embedder.embed(["сталь", "прокат"])
    assert words.texts == ["прокат", "сталь"]             # готовые векторы модель заново не считает
    assert np.array_equal(again[1], first[0])


def test_threads_do_not_repeat_each_others_work(tmp_path, monkeypatch):
    monkeypatch.setattr("backend.match.dense.BATCH", 1)
    other = CachedEmbedder(Words(), tmp_path / "cache.db")

    class Interrupted(Words):
        def embed(self, texts):
            if not self.texts:                            # пока считается первая партия, другой поток посчитал вторую
                other.embed(["сталь"])
            return super().embed(texts)

    words = Interrupted()
    assert len(CachedEmbedder(words, tmp_path / "cache.db").embed(["прокат", "сталь", "цех"])) == 3
    assert words.texts == ["прокат", "цех"]


def test_http_embedder_and_settings():
    seen = []

    def handle(request):
        body = json.loads(request.content)
        seen.append(body)
        if body["input"] == ["down"]:
            return httpx.Response(500)
        data = [{"index": i, "embedding": [float(len(text)), 1.0]} for i, text in enumerate(body["input"])][::-1]
        return httpx.Response(200, json={"data": data})

    embedder = HttpEmbedder("http://llm.local/v1/", "bge-m3", transport=httpx.MockTransport(handle))
    vectors = embedder.embed(["а", "ббб"])
    assert seen[0]["model"] == "bge-m3" and [v[0] for v in vectors] == [1.0, 3.0]
    with pytest.raises(LLMUnavailable):
        embedder.embed(["down"])
    assert make_embedder(Settings(llm_backend="openai", embed_model="")) is None
    assert make_embedder(Settings(llm_backend="off", embed_model="bge-m3")) is None
