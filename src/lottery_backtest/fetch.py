# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
"""Fetch real historical draws from 500.com 开奖历史 (datachart.500.com) and cache as CSV.

官方接口（cwl.gov.cn / sporttery.cn）有 WAF 反爬，自动化访问常被拦截，
因此默认使用 500 彩票网公开的历史开奖页面；数据可与官方公告逐期核对。
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
import requests

from .games import GAMES

URL = "https://datachart.500.com/{code}/history/newinc/history.php?start={start}&end={end}"
START = {"ssq": "03001", "dlt": "07001"}
ROW_RE = re.compile(r'<tr class="t_tr1">\s*<!--<td>2</td>-->(.*?)</tr>', re.S)
TD_RE = re.compile(r"<td[^>]*>(.*?)</td>", re.S)


def parse_html(html: str, code: str) -> pd.DataFrame:
    g = GAMES[code]
    n = g.main_pick + g.extra_pick
    rows = []
    for m in ROW_RE.finditer(html):
        cells = [re.sub(r"<[^>]+>|&nbsp;", "", c).strip() for c in TD_RE.findall(m.group(1))]
        if len(cells) < n + 2:
            continue
        nums = [int(x) for x in cells[1:1 + n]]
        rows.append({
            "issue": cells[0],
            "date": cells[-1],
            **{f"m{i+1}": v for i, v in enumerate(nums[:g.main_pick])},
            **{f"e{i+1}": v for i, v in enumerate(nums[g.main_pick:])},
        })
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.drop_duplicates("issue").sort_values("issue").reset_index(drop=True)
    return df


def validate(df: pd.DataFrame, code: str) -> None:
    g = GAMES[code]
    mc = [f"m{i+1}" for i in range(g.main_pick)]
    ec = [f"e{i+1}" for i in range(g.extra_pick)]
    assert df[mc].min().min() >= 1 and df[mc].max().max() <= g.main_max
    assert df[ec].min().min() >= 1 and df[ec].max().max() <= g.extra_max
    assert (df[mc].nunique(axis=1) == g.main_pick).all(), "duplicate main numbers"


def fetch(code: str, cache_dir: str | Path = "data", refresh: bool = False) -> pd.DataFrame:
    path = Path(cache_dir) / f"{code}.csv"
    if path.exists() and not refresh:
        return load(code, cache_dir)
    url = URL.format(code=code, start=START[code], end="99999")
    r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=60)
    r.raise_for_status()
    df = parse_html(r.content.decode("utf-8", errors="replace"), code)
    if df.empty:
        raise RuntimeError("no draws parsed; source format may have changed")
    validate(df, code)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return df


def load(code: str, cache_dir: str | Path = "data") -> pd.DataFrame:
    return pd.read_csv(Path(cache_dir) / f"{code}.csv", dtype={"issue": str})


def split(df: pd.DataFrame, code: str):
    g = GAMES[code]
    main = df[[f"m{i+1}" for i in range(g.main_pick)]].to_numpy()
    extra = df[[f"e{i+1}" for i in range(g.extra_pick)]].to_numpy()
    return main, extra
