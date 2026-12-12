# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""Walk-forward backtest: at draw t, strategy uses draws [0, t) and buys tickets for draw t.

Only the out-of-sample segment (after `train` warm-up draws) is scored.
"""
from __future__ import annotations

import numpy as np

from .games import Game
from .strategies import RandomStrategy, Strategy


def run(game: Game, main, extra, strategy: Strategy, train: int = 500,
        tickets_per_draw: int = 1, seed: int = 0, exclude_floating: bool = False) -> dict:
    rng = np.random.default_rng(seed)
    n_tiers = len(game.tiers)
    hits = np.zeros(n_tiers + 1, dtype=int)  # index 0 = no prize
    returns = []
    for t in range(train, len(main)):
        for _ in range(tickets_per_draw):
            tm, te = strategy.pick(game, main[:t], extra[:t], rng)
            tier = game.check(tm, te, main[t], extra[t])
            if tier is None:
                hits[0] += 1
                returns.append(0.0)
            else:
                hits[tier] += 1
                p = 0.0 if (exclude_floating and tier in game.floating) else game.prizes[tier]
                returns.append(p)
    r = np.asarray(returns)
    n = len(r)
    mean = r.mean()
    se = r.std(ddof=1) / np.sqrt(n)
    return {
        "strategy": strategy.name,
        "tickets": n,
        "tier_hits": {k: int(hits[k]) for k in range(1, n_tiers + 1)},
        "win_rate": float((hits[1:].sum()) / n),
        "mean_return": float(mean),
        "ci95": (float(mean - 1.96 * se), float(mean + 1.96 * se)),
        "rtp": float(mean / game.ticket_price),
        "returns": r,
    }


def random_baseline_distribution(game: Game, main, extra, train=500, runs=200, seed=0,
                                 exclude_floating=True):
    """Mean return per ticket of many independent random-ticket runs -> null distribution."""
    out = []
    for i in range(runs):
        res = run(game, main, extra, RandomStrategy(), train=train, seed=seed + i,
                  exclude_floating=exclude_floating)
        out.append(res["mean_return"])
    return np.asarray(out)


def theoretical_tier_probs(game: Game) -> dict:
    """Exact per-ticket probability of each tier (hypergeometric)."""
    from math import comb
    M, k, E, j = game.main_max, game.main_pick, game.extra_max, game.extra_pick
    tot = comb(M, k) * comb(E, j)
    probs = {}
    for tier, combos in game.tiers.items():
        c = sum(comb(k, a) * comb(M - k, k - a) * comb(j, b) * comb(E - j, j - b) for a, b in combos)
        probs[tier] = c / tot
    return probs
