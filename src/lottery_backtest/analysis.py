# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
"""Descriptive statistics and uniformity tests."""
from __future__ import annotations

import numpy as np
from scipy import stats

from .games import Game


def frequency(arr: np.ndarray, max_n: int) -> np.ndarray:
    """Counts for numbers 1..max_n (index 0 -> number 1)."""
    return np.bincount(arr.ravel(), minlength=max_n + 1)[1:]


def chi_square_uniform(arr: np.ndarray, max_n: int):
    """Chi-square goodness of fit vs uniform. Each number expected equally often."""
    obs = frequency(arr, max_n)
    res = stats.chisquare(obs)
    return float(res.statistic), float(res.pvalue)


def omission(arr: np.ndarray, max_n: int) -> np.ndarray:
    """当前遗漏: draws since each number last appeared (len(arr) if never)."""
    n = len(arr)
    om = np.full(max_n, n)
    for i in range(n - 1, -1, -1):
        for v in arr[i]:
            if om[v - 1] == n:
                om[v - 1] = n - 1 - i
    return om


def hot_cold(arr: np.ndarray, max_n: int, window: int = 50, k: int = 5):
    f = frequency(arr[-window:], max_n)
    order = np.argsort(-f, kind="stable")
    return (order[:k] + 1).tolist(), (order[::-1][:k] + 1).tolist()


def odd_even(arr: np.ndarray) -> dict:
    odds = (arr % 2 == 1).sum(axis=1)
    vals, cnt = np.unique(odds, return_counts=True)
    return {int(v): int(c) for v, c in zip(vals, cnt)}


def sums(arr: np.ndarray) -> np.ndarray:
    return arr.sum(axis=1)


def summary(game: Game, main: np.ndarray, extra: np.ndarray) -> dict:
    cm, pm = chi_square_uniform(main, game.main_max)
    ce, pe = chi_square_uniform(extra, game.extra_max)
    hot, cold = hot_cold(main, game.main_max)
    s = sums(main)
    return {
        "draws": len(main),
        "chi2_main": cm, "p_main": pm,
        "chi2_extra": ce, "p_extra": pe,
        "hot_main_last50": hot, "cold_main_last50": cold,
        "max_omission_main": int(omission(main, game.main_max).max()),
        "odd_count_dist": odd_even(main),
        "sum_mean": float(s.mean()), "sum_std": float(s.std()),
    }
