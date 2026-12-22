"""
strategy/options_signals.py
───────────────────────────
The trading rules of the options fair-value module (spec E1) as pure functions:
entry edges for YES and NO, as maker and as taker; the maker limit price;
fractional-Kelly sizing; the per-underlying direction cap; requoting; and the
mean-reversion exit.

The shadow study (scripts/options_shadow_study.py) runs exactly these rules on
recorded books, so what it reports is what a guard built on them would have done.
The live guard (execution/options_guard.py) comes only after that study's go/no-go
gate, and is to import these, not re-derive them.

Two of the spec's numbers were corrected by measurement on 2026-12-06:
  - the daily crypto price markets charge takers 0.01 x p(1-p) a share (Gamma
    feeSchedule, feeType crypto_fees_v2): 0.25 c at p = 0.5, not 1.75 c. The
    taker price band, meant to dodge that fee, is kept as a parameter so the
    shadow study can measure what it is worth.
  - Deribit's SOL and XRP option books are empty, and the venues that do quote
    them (Bybit, OKX, Binance) were 15-40+ vol points wide near the money: too
    loose a fair value for a 4-5 c edge. The shadow study watches BTC and ETH;
    SOL/XRP stay for the spec's Phase 3 (core/options_feed.py can price them).

Nothing here does I/O.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, replace
from typing import Iterable, NamedTuple

_EPS = 1e-9


def _env(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except (TypeError, ValueError):
        return float(default)


# What a position does inside the last min_time_to_end_h (exit_decision).
END_MODES = ("coinflip", "hold", "rules")


@dataclass(frozen=True)
class Params:
    """The E1 knobs, named as the spec's OPTIONS_* switches."""
    min_edge_maker:     float = 0.04    # OPTIONS_MIN_EDGE_MAKER
    min_edge_taker:     float = 0.05    # OPTIONS_MIN_EDGE_TAKER
    taker_band:         float = 0.15    # OPTIONS_TAKER_BAND: taker only at p <= band or >= 1-band; 0.5 = anywhere
    max_spread:         float = 0.05    # OPTIONS_MAX_SPREAD: wider books are not entered
    vrp_buffer:         float = 0.005   # OPTIONS_VRP_BUFFER: every entry
    vrp_longshot_extra: float = 0.02    # OPTIONS_VRP_LONGSHOT_EXTRA: more when the bet wins less than half the time
    kelly_fraction:     float = 0.20    # OPTIONS_KELLY_FRACTION
    budget_usdc:        float = 50.0    # OPTIONS_BUDGET_USDC
    max_pos_usdc:       float = 10.0    # OPTIONS_MAX_POS_USDC
    max_underlying_usdc: float = 20.0   # OPTIONS_MAX_UNDERLYING_USDC, per coin and direction
    max_per_expiry:     int = 2         # OPTIONS_MAX_PER_EXPIRY, positions per coin and expiry
    min_time_to_end_h:  float = 6.0     # OPTIONS_MIN_TIME_TO_END_H: no new entry closer than this
    exit_capture:       float = 0.65    # OPTIONS_EXIT_CAPTURE; 99 = no take-profit, fair value reached still sells
    requote_move:       float = 0.005   # OPTIONS_REQUOTE_MOVE: fair-value move that re-prices a resting order
    coinflip_give:      float = 0.02    # near expiry, give up at most this much of fair value to get out
    min_shares:         float = 5.0     # the exchange's minimum limit order
    min_taker_usdc:     float = 1.0     # the exchange's minimum marketable BUY
    end_mode:           str = "coinflip"  # OPTIONS_END_MODE, inside min_time_to_end_h: see exit_decision
    maker_ticks:        int = 1         # OPTIONS_MAKER_TICKS: a maker bid this many ticks over the best bid

    @classmethod
    def from_env(cls) -> "Params":
        d = cls()
        end_mode = os.environ.get("OPTIONS_END_MODE", d.end_mode).strip().lower() or d.end_mode
        if end_mode not in END_MODES:
            raise ValueError(f"OPTIONS_END_MODE={end_mode!r}: one of {', '.join(END_MODES)}")
        return cls(
            end_mode=end_mode,
            maker_ticks=max(1, int(_env("OPTIONS_MAKER_TICKS", d.maker_ticks))),
            min_edge_maker=_env("OPTIONS_MIN_EDGE_MAKER", d.min_edge_maker),
            min_edge_taker=_env("OPTIONS_MIN_EDGE_TAKER", d.min_edge_taker),
            taker_band=_env("OPTIONS_TAKER_BAND", d.taker_band),
            max_spread=_env("OPTIONS_MAX_SPREAD", d.max_spread),
            vrp_buffer=_env("OPTIONS_VRP_BUFFER", d.vrp_buffer),
            vrp_longshot_extra=_env("OPTIONS_VRP_LONGSHOT_EXTRA", d.vrp_longshot_extra),
            kelly_fraction=_env("OPTIONS_KELLY_FRACTION", d.kelly_fraction),
            budget_usdc=_env("OPTIONS_BUDGET_USDC", d.budget_usdc),
            max_pos_usdc=_env("OPTIONS_MAX_POS_USDC", d.max_pos_usdc),
            max_underlying_usdc=_env("OPTIONS_MAX_UNDERLYING_USDC", d.max_underlying_usdc),
            max_per_expiry=int(_env("OPTIONS_MAX_PER_EXPIRY", d.max_per_expiry)),
            min_time_to_end_h=_env("OPTIONS_MIN_TIME_TO_END_H", d.min_time_to_end_h),
            exit_capture=_env("OPTIONS_EXIT_CAPTURE", d.exit_capture),
            requote_move=_env("OPTIONS_REQUOTE_MOVE", d.requote_move),
        )

    def with_(self, **kw) -> "Params":
        return replace(self, **kw)


# ═══════════════════════════════════════════════════════════════════════════════
# Books and costs
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class Book:
    """Best levels of one token. A NO book is the YES book mirrored."""
    bid:      "float | None"
    ask:      "float | None"
    bid_size: float = 0.0
    ask_size: float = 0.0
    tick:     float = 0.001

    def mirrored(self) -> "Book":
        """The other token's book: its bid is 1 - this ask, its ask 1 - this bid."""
        return Book(bid=None if self.ask is None else round(1.0 - self.ask, 6),
                    ask=None if self.bid is None else round(1.0 - self.bid, 6),
                    bid_size=self.ask_size, ask_size=self.bid_size, tick=self.tick)

    @property
    def spread(self) -> "float | None":
        if self.bid is None or self.ask is None:
            return None
        return self.ask - self.bid


def taker_fee(price: float, rate: float) -> float:
    """Polymarket's taker fee per share: rate x p x (1 - p), as Gamma's feeSchedule states."""
    if not 0.0 < price < 1.0:
        return 0.0
    return rate * price * (1.0 - price)


def vrp_buffer(p_win: float, params: Params) -> float:
    """
    The margin for the options measure not being the real one. Option prices carry
    a premium for crash (and squeeze) insurance, so Q puts too much weight on the
    tails. A bet that wins only in a tail (p_win < 1/2) has Q on its side and needs
    the bigger margin; a bet against a tail has the bias working for it.
    """
    return params.vrp_buffer + (params.vrp_longshot_extra if p_win < 0.5 else 0.0)


def _floor_tick(x: float, tick: float) -> float:
    return math.floor(x / tick + 1e-9) * tick


def maker_price(fair: float, book: Book, min_edge: float, ticks: int = 1) -> "float | None":
    """
    The bid to rest for a token worth `fair` (buffer already taken off):
    min(best bid + ticks x tick, fair - min_edge), never at or above the best ask,
    on the tick grid. None when no price both clears the edge and stays a maker.
    More ticks rest further ahead of the next bidder, for that much less edge.
    """
    tick = book.tick or 0.001
    target = fair - min_edge
    if book.bid is not None:
        target = min(target, book.bid + max(1, ticks) * tick)
    if book.ask is not None:
        target = min(target, book.ask - tick)
    price = round(_floor_tick(target, tick), 6)
    if price < tick or price >= 1.0:
        return None
    return price


# ═══════════════════════════════════════════════════════════════════════════════
# Entries
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class Entry:
    side:   str      # "YES" or "NO"
    mode:   str      # "maker" or "taker"
    price:  float    # limit (maker) or ask (taker), per share
    cost:   float    # per share, fee included
    p_win:  float    # calibrated probability that this token pays 1
    edge:   float    # p_win - buffer - cost


def entries(p_cal: float, yes: Book, fee_rate: float, params: Params) -> list[Entry]:
    """
    Every entry that clears its threshold on this book, best edge first.

    Edge_YES = P_cal - Entry - Fee(Entry) - Buffer, and the same for NO with
    1 - P_cal on the mirrored book (spec 6.A). Makers pay no fee; a taker needs
    the larger edge and, unless the band is 0.5, a price at the edges.
    """
    out: list[Entry] = []
    if yes.spread is not None and yes.spread > params.max_spread + _EPS:
        return out
    for side, p_win, book in (("YES", p_cal, yes), ("NO", 1.0 - p_cal, yes.mirrored())):
        buf = vrp_buffer(p_win, params)
        fair = p_win - buf
        if book.ask is not None and 0.0 < book.ask < 1.0:
            in_band = book.ask <= params.taker_band + _EPS or book.ask >= 1.0 - params.taker_band - _EPS
            cost = book.ask + taker_fee(book.ask, fee_rate)
            edge = fair - cost
            if in_band and edge >= params.min_edge_taker - _EPS:
                out.append(Entry(side, "taker", book.ask, cost, p_win, edge))
        px = maker_price(fair, book, params.min_edge_maker, params.maker_ticks)
        if px is not None:
            edge = fair - px
            if edge >= params.min_edge_maker - _EPS:
                out.append(Entry(side, "maker", px, px, p_win, edge))
    out.sort(key=lambda e: e.edge, reverse=True)
    return out


def at_top(entry: Entry, yes: Book) -> bool:
    """
    Whether a maker entry would be the best bid alone on its own side of the book
    (best bid + tick). The live rule bids only there: a bid resting under the book
    at fair - edge fills only when the price runs through it. E1, whose bids rest
    there 95-97% of the time, filled 1 of 5,348 bids in the 2026-12-07..13 replay
    while they held the caps.
    """
    book = yes if entry.side == "YES" else yes.mirrored()
    return book.bid is None or entry.price >= book.bid + (book.tick or 0.001) - _EPS


def kelly_fraction(p_win: float, cost: float) -> float:
    """f* = (p - c) / (1 - c) for a token that costs c and pays 1 with probability p."""
    if not 0.0 < cost < 1.0:
        return 0.0
    return max(0.0, (p_win - cost) / (1.0 - cost))


def size_shares(entry: Entry, bankroll: float, params: Params, room_usdc: float) -> float:
    """
    Shares to buy: fractional Kelly of the bankroll, capped by the position cap
    and by `room_usdc` (budget and direction caps left). 0 when the result is
    under the exchange's minimums.
    """
    f = params.kelly_fraction * kelly_fraction(entry.p_win - vrp_buffer(entry.p_win, params), entry.cost)
    usdc = min(f * bankroll, params.max_pos_usdc, room_usdc)
    if usdc <= 0.0:
        return 0.0
    shares = math.floor(usdc / entry.cost * 100.0) / 100.0
    if shares < params.min_shares:
        return 0.0
    if entry.mode == "taker" and shares * entry.price < params.min_taker_usdc:
        return 0.0
    return shares


# ═══════════════════════════════════════════════════════════════════════════════
# Portfolio caps
# ═══════════════════════════════════════════════════════════════════════════════

def direction(kind: str, side: str, lo: "float | None", hi: "float | None", forward: float) -> int:
    """
    +1 if the position wins when the coin rises, -1 if it wins when it falls, 0
    for a bracket around the forward. "BTC > 90k YES", "> 92k YES" and "> 95k YES"
    are one leveraged long, not three bets (spec 6.C.2).
    """
    if kind == "above":
        d = 1
    elif lo is None:
        d = -1
    elif hi is None:
        d = 1
    elif lo >= forward:
        d = 1
    elif hi <= forward:
        d = -1
    else:
        d = 0
    return d if side == "YES" else -d


@dataclass(frozen=True)
class Exposure:
    coin:      str
    direction: int
    expiry_ts: float
    usdc:      float


def room_usdc(open_positions: Iterable[Exposure], coin: str, dirn: int, expiry_ts: float,
              params: Params) -> float:
    """
    How much more may go on (coin, direction): the direction cap less what is
    open there, the total budget less what is open anywhere, and 0 once the coin
    already has max_per_expiry positions on this expiry.
    """
    pos = list(open_positions)
    same_dir = sum(p.usdc for p in pos if p.coin == coin and p.direction == dirn)
    total = sum(p.usdc for p in pos)
    per_exp = sum(1 for p in pos if p.coin == coin and abs(p.expiry_ts - expiry_ts) < 1.0)
    if per_exp >= params.max_per_expiry:
        return 0.0
    return max(0.0, min(params.max_underlying_usdc - same_dir, params.budget_usdc - total))


# ═══════════════════════════════════════════════════════════════════════════════
# Requote and exit
# ═══════════════════════════════════════════════════════════════════════════════

def needs_requote(fair_at_post: float, fair_now: float, resting: float, book: Book,
                  params: Params) -> bool:
    """
    A resting bid is re-priced when fair value has moved requote_move since it
    was posted, or when it no longer clears the maker edge. This is what the
    earlier maker paths lacked: they sat in the queue with a price the underlying
    had already left (spec 5.4.2).
    """
    if abs(fair_now - fair_at_post) >= params.requote_move - _EPS:
        return True
    return fair_now - resting < params.min_edge_maker - _EPS


class ExitCall(NamedTuple):
    exit:   bool
    reason: str


def exit_decision(entry_cost: float, entry_edge: float, p_win_now: float,
                  bid_now: "float | None", fee_rate: float, hours_left: float,
                  params: Params) -> ExitCall:
    """
    Mean-reversion exit (spec 6.B). Taking the bid as a taker returns
    bid - fee. The calls:
      take-profit   that return has captured exit_capture of the entry edge;
      fair-reached  the bid is at or above the token's fair value, at a gain;
      ev-negative   the bid is above fair value at a loss: holding is worth less
                    than selling. The caller should require it to persist, so
                    noise does not make us pay the spread twice;
      coin-flip     within min_time_to_end_h, a token still between 0.08 and 0.92
                    is sold if that gives up at most coinflip_give of fair value;
                    near-certain ones are held to resolution.
    Inside min_time_to_end_h the end_mode decides: "coinflip" as above, "hold"
    holds everything to resolution, "rules" keeps the exits of the hours before.
    """
    if bid_now is None or bid_now <= 0.0:
        return ExitCall(False, "no bid")
    proceeds = bid_now - taker_fee(bid_now, fee_rate)
    gain = proceeds - entry_cost
    if hours_left < params.min_time_to_end_h and params.end_mode == "hold":
        return ExitCall(False, "hold to resolution")
    if hours_left < params.min_time_to_end_h and params.end_mode == "coinflip":
        if p_win_now >= 0.92 or p_win_now <= 0.08:
            return ExitCall(False, "hold to resolution")
        if proceeds >= p_win_now - params.coinflip_give:
            return ExitCall(True, "coin-flip")
        return ExitCall(False, "hold: bid too far under fair")
    if entry_edge > 0 and gain >= params.exit_capture * entry_edge:
        return ExitCall(True, "take-profit")
    if bid_now >= p_win_now:
        return ExitCall(True, "fair-reached" if gain >= 0 else "ev-negative")
    return ExitCall(False, "")
