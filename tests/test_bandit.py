"""Симуляция бандита: чему он учится и что видит."""

import numpy as np

from backend.eval import bandit


def world(feeds: int = 12, news: int = 30):
    """Важна новость с первым признаком, второй признак – шум."""
    rng = np.random.default_rng(0)
    useful = (rng.random(feeds * news) < 0.2).astype(float)
    X = np.c_[useful, rng.normal(size=feeds * news)]
    return bandit.prepared(X), useful, [np.arange(number * news, (number + 1) * news) for number in range(feeds)]


def test_learns_from_shown_news():
    Z, reward, feeds = world()
    possible = np.mean([min(reward[rows].sum(), bandit.SHOWN) for rows in feeds])
    turns = np.mean([bandit.simulate(Z, reward, feeds, 1.0, np.random.default_rng(seed))[1] for seed in range(20)],
                    axis=0)
    assert turns[0] < 0.6 * possible             # в первой ленте порядок случайный
    assert turns[-3:].mean() > 0.9 * possible    # к концу признак найден


def test_strong_exploration_costs_reward():
    Z, reward, feeds = world()

    def total(strength):
        return np.mean([bandit.simulate(Z, reward, feeds, strength, np.random.default_rng(seed))[0].sum()
                        for seed in range(20)])
    assert total(0.5) > total(20.0)


def test_same_seed_gives_same_feeds():
    Z, reward, feeds = world(4)
    first, second = (bandit.simulate(Z, reward, feeds, 1.0, np.random.default_rng(7))[0] for _ in range(2))
    assert (first == second).all()


def test_repository_sample_is_readable():
    X, reward, companies = bandit.read_pairs()
    assert len(X) == len(reward) == len(companies) and set(reward) == {0.0, 1.0} and len(set(companies)) == 24
