"""Pluggable ticket strategies. Each strategy sees ONLY past draws (no look-ahead)."""
from __future__ import annotations

import numpy as np

from .analysis import frequency, omission
from .games import Game


class Strategy:
    name = "base"

    def pick(self, game: Game, hist_main, hist_extra, rng: np.random.Generator):
        raise NotImplementedError


def _top(scores, k, rng):
    # tie-break randomly
    jitter = rng.random(len(scores)) * 1e-6
    return sorted((np.argsort(-(scores + jitter))[:k] + 1).tolist())


class RandomStrategy(Strategy):
    name = "random"

    def pick(self, game, hm, he, rng):
        m = sorted(rng.choice(game.main_max, game.main_pick, replace=False) + 1)
        e = sorted(rng.choice(game.extra_max, game.extra_pick, replace=False) + 1)
        return [int(x) for x in m], [int(x) for x in e]


class HotStrategy(Strategy):
    """选近 window 期出现最多的号码。"""
    def __init__(self, window=50):
        self.window = window
        self.name = f"hot{window}"

    def pick(self, game, hm, he, rng):
        return (_top(frequency(hm[-self.window:], game.main_max).astype(float), game.main_pick, rng),
                _top(frequency(he[-self.window:], game.extra_max).astype(float), game.extra_pick, rng))


class ColdStrategy(HotStrategy):
    """选近 window 期出现最少的号码（"冷号回补"假设）。"""
    def __init__(self, window=50):
        super().__init__(window)
        self.name = f"cold{window}"

    def pick(self, game, hm, he, rng):
        return (_top(-frequency(hm[-self.window:], game.main_max).astype(float), game.main_pick, rng),
                _top(-frequency(he[-self.window:], game.extra_max).astype(float), game.extra_pick, rng))


class OmissionStrategy(Strategy):
    """选当前遗漏最大的号码（"久未出现该出了"假设）。"""
    name = "omission"

    def pick(self, game, hm, he, rng):
        return (_top(omission(hm, game.main_max).astype(float), game.main_pick, rng),
                _top(omission(he, game.extra_max).astype(float), game.extra_pick, rng))


STRATEGIES = {
    "random": RandomStrategy,
    "hot": HotStrategy,
    "cold": ColdStrategy,
    "omission": OmissionStrategy,
}
