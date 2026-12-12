# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
from math import comb

import numpy as np
import pytest

from lottery_backtest.analysis import chi_square_uniform, frequency, omission, odd_even
from lottery_backtest.backtest import run, theoretical_tier_probs
from lottery_backtest.fetch import parse_html
from lottery_backtest.games import DLT, SSQ
from lottery_backtest.strategies import STRATEGIES


@pytest.mark.parametrize("mh,eh,tier", [
    (6, 1, 1), (6, 0, 2), (5, 1, 3), (5, 0, 4), (4, 1, 4), (4, 0, 5), (3, 1, 5),
    (2, 1, 6), (1, 1, 6), (0, 1, 6), (3, 0, None), (2, 0, None), (0, 0, None),
])
def test_ssq_tiers(mh, eh, tier):
    assert SSQ.prize_tier(mh, eh) == tier


@pytest.mark.parametrize("mh,eh,tier", [
    (5, 2, 1), (5, 1, 2), (5, 0, 3), (4, 2, 4), (4, 1, 5), (3, 2, 6), (4, 0, 7),
    (3, 1, 8), (2, 2, 8), (3, 0, 9), (2, 1, 9), (1, 2, 9), (0, 2, 9),
    (2, 0, None), (1, 1, None), (0, 1, None), (0, 0, None),
])
def test_dlt_tiers(mh, eh, tier):
    assert DLT.prize_tier(mh, eh) == tier


def test_check_real_ticket():
    assert SSQ.check([1, 2, 3, 4, 5, 6], [7], [1, 2, 3, 4, 5, 6], [7]) == 1
    assert SSQ.check([1, 2, 3, 4, 5, 9], [8], [1, 2, 3, 4, 5, 6], [7]) == 4
    assert DLT.check([1, 2, 3, 30, 31], [1, 2], [1, 2, 3, 4, 5], [1, 3]) == 8


def test_ssq_jackpot_probability():
    p = theoretical_tier_probs(SSQ)
    assert p[1] == pytest.approx(1 / (comb(33, 6) * 16))
    assert 1 / p[1] == pytest.approx(17_721_088)


def test_dlt_jackpot_probability():
    p = theoretical_tier_probs(DLT)
    assert 1 / p[1] == pytest.approx(21_425_712)


def test_tier_probabilities_sum_below_one():
    for g in (SSQ, DLT):
        assert 0 < sum(theoretical_tier_probs(g).values()) < 1


def test_parse_html():
    html = ('<tr class="t_tr1"><!--<td>2</td>--><td>03001</td><td class="t_cfont2">10</td>'
            '<td>11</td><td>12</td><td>13</td><td>26</td><td>28</td><td class="t_cfont4">11</td>'
            '<td>10&nbsp;</td><td>1</td><td>2003-02-23</td></tr>')
    df = parse_html(html, "ssq")
    assert df.iloc[0]["issue"] == "03001"
    assert list(df.iloc[0][["m1", "m6", "e1"]]) == [10, 28, 11]
    assert df.iloc[0]["date"] == "2003-02-23"


def test_frequency_and_omission():
    arr = np.array([[1, 2], [2, 3], [3, 4]])
    assert frequency(arr, 4).tolist() == [1, 2, 2, 1]
    assert omission(arr, 5).tolist() == [2, 1, 0, 0, 3]
    assert odd_even(arr) == {1: 3}


def test_chi_square_uniform_perfect():
    arr = np.tile(np.arange(1, 7), (10, 1))
    stat, p = chi_square_uniform(arr, 6)
    assert stat == 0 and p == 1


@pytest.mark.parametrize("name", list(STRATEGIES))
def test_strategies_valid_tickets(name):
    rng = np.random.default_rng(1)
    main = np.array([sorted(rng.choice(33, 6, replace=False) + 1) for _ in range(80)])
    extra = rng.integers(1, 17, size=(80, 1))
    s = STRATEGIES[name]()
    m, e = s.pick(SSQ, main, extra, rng)
    assert len(set(m)) == 6 and all(1 <= x <= 33 for x in m)
    assert len(e) == 1 and 1 <= e[0] <= 16
    res = run(SSQ, main, extra, s, train=50)
    assert res["tickets"] == 30
