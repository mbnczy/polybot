"""The pure parts of the Phase 1 shadow study (scripts/options_shadow_study.py)."""

from __future__ import annotations

import math
import random
from types import SimpleNamespace

import pytest

import scripts.options_shadow_study as shadow
from strategy import options_signals as sig
from strategy.options_pricer import SVI, Slice, SliceReport, Surface

H = 3600.0
T0 = 1_796_500_000.0
EXP = T0 + 48 * H
CID = "0x" + "cd" * 32


def test_short_ids_keep_a_ladder_apart():
    # Live Gamma condition ids of one bracket event (2026-12-08): equal for 60 hex digits.
    ladder = [f"0x025deb9a0a06125e3ea3d58ab4a86aff3e000b000000000000000000000000{i:02x}00" for i in range(11)]
    ids = {shadow.short_id(c) for c in ladder}
    assert len(ids) == 11 and all(len(i) == 16 for i in ids)
    assert shadow.short_id(ladder[0]) == shadow.short_id(ladder[0])


def _level(px: str, sz: str) -> dict:
    return {"price": px, "size": sz}


def test_top_of_book_takes_the_best_levels_and_two_cents_of_depth():
    top = shadow.top_of_book({
        "bids": [_level("0.25", "100"), _level("0.29", "5"), _level("0.30", "10")],
        "asks": [_level("0.36", "4"), _level("0.33", "7")]})
    assert (top.bid, top.ask, top.bid_size, top.ask_size) == (0.30, 0.33, 10.0, 7.0)
    assert top.bid_depth == pytest.approx(0.30 * 10 + 0.29 * 5)     # 0.25 is 5 c away
    assert top.ask_depth == pytest.approx(0.33 * 7)                  # 0.36 is 3 c away
    empty = shadow.top_of_book({"bids": [], "asks": []})
    assert (empty.bid, empty.ask, empty.bid_size, empty.bid_depth) == (None, None, 0.0, 0.0)


def test_anomalies_compare_the_fit_with_the_other_venues():
    calm = SliceReport(1.0, 20, True, "", 1.200, 0.01,
                       {"deribit": 1.20, "okx": 1.158, "bybit": 1.176, "binance": 1.184})
    split = SliceReport(2.0, 20, True, "", 1.200, 0.01,
                        {"deribit": 1.20, "okx": 1.14, "bybit": 1.15, "binance": 1.16})
    refused = SliceReport(3.0, 3, False, "3 usable quotes, 5 needed", None, None, {"okx": 1.0})
    got = shadow.anomalies("BTC", [calm, split, refused])
    assert got == {1.0: False, 2.0: True}     # 1.20 vs median 1.176; 1.20 vs 1.15
    # Every XRP venue is in the fit: then the venues are checked against each other.
    pooled = SliceReport(4.0, 9, True, "", 0.9, 0.02, {"bybit": 0.88, "binance": 0.92})
    assert shadow.anomalies("XRP", [pooled]) == {4.0: True}


def test_market_flags_mark_anomalous_neighbours_and_missing_slices():
    svi = SVI(0.001, 0.02, -0.3, 0.0, 0.05)
    surf = Surface("BTC", [Slice(T0 + 24 * H, 46000.0, svi), Slice(T0 + 72 * H, 46000.0, svi)], 46000.0, T0)
    between = SimpleNamespace(expiry_ts=EXP)
    assert shadow.market_flags(between, surf, {}) == ""
    assert shadow.market_flags(between, surf, {T0 + 72 * H: True}) == "a"
    assert shadow.market_flags(between, surf, {T0 + 96 * H: True}) == ""
    assert shadow.market_flags(SimpleNamespace(expiry_ts=T0 + 80 * H), surf, {}) == "x"


def test_a_strike_is_dead_only_when_both_model_and_book_sit_at_the_floor_or_ceiling():
    top = lambda bid, ask: shadow.Top(bid, ask, 0.0, 0.0, 0.0, 0.0)  # noqa: E731
    assert shadow.is_dead(0.001, top(None, 0.002))
    assert not shadow.is_dead(0.001, top(0.001, 0.010))        # someone sells it at 1 c: recorded
    assert shadow.is_dead(0.999, top(0.998, None))
    assert not shadow.is_dead(0.5, top(0.49, 0.51))


def test_a_resting_bid_fills_only_on_a_trade_strictly_through_it():
    trades = [(T0 + 100, "Yes", 0.300), (T0 + 200, "Yes", 0.299), (T0 + 300, "No", 0.701)]
    assert shadow.maker_filled(trades, "YES", 0.300, T0, T0 + 400) == T0 + 200
    assert shadow.maker_filled(trades[:1], "YES", 0.300, T0, T0 + 400) is None     # at our price: queue
    assert shadow.maker_filled(trades[2:], "YES", 0.300, T0, T0 + 400) == T0 + 300  # NO bought above 0.70
    assert shadow.maker_filled(trades, "YES", 0.300, T0 + 200, T0 + 250) is None    # (from, to]
    # A NO bid: NO trades below it, or YES bought above one minus it.
    assert shadow.maker_filled([(T0 + 50, "Yes", 0.32)], "NO", 0.69, T0, T0 + 100) == T0 + 50


def _series(rows, kind="above", lo=50000.0, hi=None) -> shadow.Series:
    meta = {"id": shadow.short_id(CID), "cid": CID, "coin": "BTC", "kind": kind, "lo": lo, "hi": hi,
            "exp": EXP, "fee": 0.01, "tick": 0.001, "min": 5}
    s = shadow.Series(meta)
    for t, pq, bb, ba, fl in rows:
        s.t.append(int(t)); s.pq.append(pq); s.bb.append(bb); s.ba.append(ba)   # noqa: E702
        s.bs.append(1000.0); s.as_.append(1000.0); s.fl.append(fl)              # noqa: E702
        s.F.append(46000.0); s.iv.append(1.2)                                   # noqa: E702
    return s


def test_a_taker_entry_is_booked_at_the_ask_plus_fee_and_settles_at_one():
    P = sig.Params().with_(budget_usdc=200.0)   # on 50 USDC, Kelly buys 0.92 USDC: under the 1 USDC minimum
    rows = [(T0, 0.20, 0.080, 0.090, ""), (T0 + 300, 0.20, 0.080, 0.090, ""), (T0 + 600, 0.20, 0.080, 0.090, "")]
    s = _series(rows)
    res = shadow.simulate({s.meta["id"]: s}, {CID: 1}, {}, P, now=EXP + H, allow_maker=False)
    (tr,) = res.trades
    cost = 0.090 + sig.taker_fee(0.090, 0.01)
    assert (tr["side"], tr["mode"], tr["why"]) == ("YES", "taker", "resolution")
    assert tr["cost"] == pytest.approx(cost)
    assert tr["shares"] >= P.min_shares and tr["shares"] * cost <= P.max_pos_usdc + 1e-9
    assert tr["pnl"] == pytest.approx((1.0 - cost) * tr["shares"])
    # Capital is held from the entry to the settlement, past the record's last look.
    assert res.capital_seconds == pytest.approx(cost * tr["shares"] * (EXP - T0))
    assert res.open_end == 0


def test_a_maker_bid_fills_on_a_later_trade_through_it_and_pays_no_fee():
    P = sig.Params().with_(budget_usdc=200.0)
    rows = [(T0, 0.45, 0.320, 0.360, ""), (T0 + 300, 0.45, 0.320, 0.360, ""), (T0 + 600, 0.45, 0.320, 0.360, "")]
    s = _series(rows)
    trades = {CID: [(T0 + 100, "Yes", 0.30)]}
    res = shadow.simulate({s.meta["id"]: s}, {CID: 0}, trades, P, now=EXP + H)
    assert (res.maker_posts, res.maker_fills) == (1, 1)
    (tr,) = res.trades
    assert (tr["side"], tr["mode"], tr["cost"], tr["opened"]) == ("YES", "maker", pytest.approx(0.321), T0 + 100)
    assert tr["pnl"] == pytest.approx(-0.321 * tr["shares"])


def test_no_entry_on_an_anomalous_surface_or_too_close_to_the_end():
    P = sig.Params()
    anomalous = _series([(T0, 0.20, 0.080, 0.090, "a")])
    late = _series([(EXP - 5 * H, 0.20, 0.080, 0.090, "")])
    for s in (anomalous, late):
        res = shadow.simulate({s.meta["id"]: s}, {CID: 1}, {}, P, now=EXP + H, allow_maker=False)
        assert res.trades == [] and res.maker_posts == 0


def test_the_gap_half_life_comes_from_a_pooled_ar1():
    rnd = random.Random(5)
    s = _series([])
    g = 0.0
    for i in range(2000):
        g = 0.5 * g + rnd.gauss(0.0, 0.01)       # phi 0.5 per 30 minutes: half-life 30 minutes
        s.t.append(int(T0 + i * 1800)); s.pq.append(0.5)                       # noqa: E702
        s.bb.append(0.5 + g - 0.005); s.ba.append(0.5 + g + 0.005)             # noqa: E702
    hl, n = shadow.half_life_hours({"m": s})
    assert n == 1999
    assert hl == pytest.approx(0.5, abs=0.06)
    assert shadow.half_life_hours({"m": _series([(T0, 0.5, 0.49, 0.51, "")])}) == (None, 0)


def test_vrp_uses_the_latest_realized_vol_before_the_snapshot():
    s = _series([(T0, 0.2, 0.08, 0.09, ""), (T0 + 3 * H, 0.2, 0.08, 0.09, "")])
    rv = {"BTC": [(int(T0 - H), 1.0), (int(T0 + 2 * H), 1.1)]}
    assert shadow._vrp_at(s, 0, rv) == pytest.approx(1.2 - 1.0)
    assert shadow._vrp_at(s, 1, rv) == pytest.approx(1.2 - 1.1)
    assert shadow._vrp_at(s, 0, {}) == 0.0
    assert math.isfinite(shadow._vrp_at(s, 0, {"BTC": [(int(T0 + H), 1.0)]}))


def test_positions_still_held_are_listed_and_marked():
    P = sig.Params().with_(budget_usdc=200.0)
    s = _series([(T0, 0.20, 0.080, 0.090, ""), (T0 + 300, 0.25, 0.120, 0.130, "")])
    res = shadow.simulate({s.meta["id"]: s}, {}, {}, P, now=T0 + H, allow_maker=False)
    assert res.trades == [] and res.open_end == 1
    (p,) = res.open_positions
    cost, at_bid, at_fair = shadow.mark_open({s.meta["id"]: s}, res.open_positions)
    assert cost == pytest.approx(p.cost * p.shares)
    assert at_bid == pytest.approx((0.120 - sig.taker_fee(0.120, 0.01)) * p.shares)
    assert at_fair == pytest.approx(0.25 * p.shares)
