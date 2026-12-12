# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
"""Matplotlib charts saved to docs/."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .analysis import frequency, sums


def freq_chart(game, main, extra, out: Path):
    fig, ax = plt.subplots(1, 2, figsize=(13, 4), gridspec_kw={"width_ratios": [2, 1]})
    for a, arr, mx, label in ((ax[0], main, game.main_max, "main"), (ax[1], extra, game.extra_max, "extra")):
        f = frequency(arr, mx)
        a.bar(np.arange(1, mx + 1), f, color="tab:red" if label == "main" else "tab:blue")
        a.axhline(arr.size / mx, color="k", ls="--", lw=1, label="uniform expectation")
        a.set_title(f"{game.code.upper()} {label} number frequency ({len(arr)} draws)")
        a.set_xlabel("number"); a.legend()
    fig.tight_layout(); fig.savefig(out, dpi=110); plt.close(fig)


def sum_chart(game, main, out: Path):
    fig, ax = plt.subplots(figsize=(7, 4))
    s = sums(main)
    ax.hist(s, bins=40, color="tab:gray")
    ax.set_title(f"{game.code.upper()} main-number sum distribution (mean {s.mean():.1f})")
    ax.set_xlabel("sum"); fig.tight_layout(); fig.savefig(out, dpi=110); plt.close(fig)


def backtest_chart(game, results, null, out: Path):
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(null, bins=30, color="lightgray", label="random tickets (null, 2.5%-97.5%)")
    lo, hi = np.percentile(null, [2.5, 97.5])
    ax.axvspan(lo, hi, color="gray", alpha=0.2)
    for i, r in enumerate(results):
        ax.axvline(r["mean_return_fixed"], color=f"C{i}", lw=2, label=r["strategy"])
    ax.set_title(f"{game.code.upper()} out-of-sample return per 2-yuan ticket (fixed tiers only)")
    ax.set_xlabel("CNY per ticket"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out, dpi=110); plt.close(fig)
