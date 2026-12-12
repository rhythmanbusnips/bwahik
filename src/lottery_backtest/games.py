# 📡 Trading signals: https://194-242-56-10.sslip.io/m/gh
"""Game definitions and official prize rules.

奖级规则（固定奖金为官方规则；浮动奖用固定估计值，仅用于计算期望回报）:

双色球 SSQ（2 元/注）:
  一等奖 6+1 浮动 / 二等奖 6+0 浮动 / 三等奖 5+1 3000 / 四等奖 5+0 或 4+1 200
  五等奖 4+0 或 3+1 10 / 六等奖 2+1、1+1、0+1 5

大乐透 DLT（2 元/注，基本投注，2019 年 9 奖级规则）:
  一等 5+2 浮动 / 二等 5+1 浮动 / 三等 5+0 10000 / 四等 4+2 3000 / 五等 4+1 300
  六等 3+2 200 / 七等 4+0 100 / 八等 3+1 或 2+2 15 / 九等 3+0、2+1、1+2、0+2 5
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Game:
    code: str
    name: str
    main_max: int
    main_pick: int
    extra_max: int
    extra_pick: int
    ticket_price: float
    # tier -> list of (main_hits, extra_hits)
    tiers: dict = field(default_factory=dict)
    # tier -> prize in CNY (floating tiers use an assumed estimate)
    prizes: dict = field(default_factory=dict)
    floating: tuple = ()

    def prize_tier(self, main_hits: int, extra_hits: int) -> int | None:
        for tier, combos in self.tiers.items():
            if (main_hits, extra_hits) in combos:
                return tier
        return None

    def check(self, ticket_main, ticket_extra, draw_main, draw_extra):
        mh = len(set(ticket_main) & set(draw_main))
        eh = len(set(ticket_extra) & set(draw_extra))
        return self.prize_tier(mh, eh)


SSQ = Game(
    code="ssq", name="双色球", main_max=33, main_pick=6, extra_max=16, extra_pick=1,
    ticket_price=2.0,
    tiers={1: [(6, 1)], 2: [(6, 0)], 3: [(5, 1)], 4: [(5, 0), (4, 1)],
           5: [(4, 0), (3, 1)], 6: [(2, 1), (1, 1), (0, 1)]},
    prizes={1: 5_000_000, 2: 150_000, 3: 3000, 4: 200, 5: 10, 6: 5},
    floating=(1, 2),
)

DLT = Game(
    code="dlt", name="大乐透", main_max=35, main_pick=5, extra_max=12, extra_pick=2,
    ticket_price=2.0,
    tiers={1: [(5, 2)], 2: [(5, 1)], 3: [(5, 0)], 4: [(4, 2)], 5: [(4, 1)],
           6: [(3, 2)], 7: [(4, 0)], 8: [(3, 1), (2, 2)],
           9: [(3, 0), (2, 1), (1, 2), (0, 2)]},
    prizes={1: 8_000_000, 2: 150_000, 3: 10000, 4: 3000, 5: 300, 6: 200, 7: 100, 8: 15, 9: 5},
    floating=(1, 2),
)

GAMES = {"ssq": SSQ, "dlt": DLT}
