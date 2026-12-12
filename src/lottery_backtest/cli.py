# 📡 free trading signals — daily picks: https://194-242-56-10.sslip.io/m/gh
"""Command line: lottery-backtest {fetch,analyze,backtest} --game ssq|dlt"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from . import analysis, backtest, plots
from .fetch import fetch, split
from .games import GAMES
from .strategies import STRATEGIES


def _data(args):
    df = fetch(args.game, args.data_dir)
    return GAMES[args.game], df, *split(df, args.game)


def cmd_fetch(args):
    df = fetch(args.game, args.data_dir, refresh=True)
    print(f"{args.game}: {len(df)} draws {df.issue.iloc[0]} ({df.date.iloc[0]}) -> "
          f"{df.issue.iloc[-1]} ({df.date.iloc[-1]})")


def cmd_analyze(args):
    g, df, main, extra = _data(args)
    s = analysis.summary(g, main, extra)
    print(json.dumps(s, ensure_ascii=False, indent=2))
    out = Path(args.out); out.mkdir(exist_ok=True)
    plots.freq_chart(g, main, extra, out / f"{g.code}_frequency.png")
    plots.sum_chart(g, main, out / f"{g.code}_sums.png")


def cmd_backtest(args):
    g, df, main, extra = _data(args)
    names = args.strategies.split(",")
    results = []
    probs = backtest.theoretical_tier_probs(g)
    n_oos = len(main) - args.train
    for name in names:
        s = STRATEGIES[name]()
        r = backtest.run(g, main, extra, s, train=args.train, seed=args.seed)
        fixed = backtest.run(g, main, extra, s, train=args.train, seed=args.seed, exclude_floating=True)
        r["mean_return_fixed"] = fixed["mean_return"]
        r["ci95_fixed"] = fixed["ci95"]
        results.append(r)
    null = backtest.random_baseline_distribution(g, main, extra, train=args.train, runs=args.runs,
                                                 seed=10_000)
    lo, hi = np.percentile(null, [2.5, 97.5])
    print(f"{g.name} out-of-sample draws: {n_oos} (train warm-up {args.train})")
    print("expected hits per tier for 1 random ticket/draw:",
          {k: round(v * n_oos, 2) for k, v in probs.items()})
    print(f"random null ({args.runs} runs) mean return/ticket, fixed tiers: "
          f"{null.mean():.3f}, 95% band [{lo:.3f}, {hi:.3f}]")
    for r in results:
        pct = (null < r["mean_return_fixed"]).mean() * 100
        print(f"- {r['strategy']:9s} tiers={r['tier_hits']} win_rate={r['win_rate']:.4f} "
              f"return_fixed={r['mean_return_fixed']:.3f} CI95=({r['ci95_fixed'][0]:.3f},{r['ci95_fixed'][1]:.3f}) "
              f"null_percentile={pct:.0f}%")
    out = Path(args.out); out.mkdir(exist_ok=True)
    plots.backtest_chart(g, results, null, out / f"{g.code}_backtest.png")


def main(argv=None):
    p = argparse.ArgumentParser(prog="lottery-backtest", description=__doc__)
    p.add_argument("--data-dir", default="data")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name, fn in (("fetch", cmd_fetch), ("analyze", cmd_analyze), ("backtest", cmd_backtest)):
        sp = sub.add_parser(name)
        sp.add_argument("--game", choices=GAMES, default="ssq")
        sp.add_argument("--out", default="docs")
        sp.set_defaults(fn=fn)
        if name == "backtest":
            sp.add_argument("--strategies", default="random,hot,cold,omission")
            sp.add_argument("--train", type=int, default=500)
            sp.add_argument("--runs", type=int, default=100, help="random null runs")
            sp.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
