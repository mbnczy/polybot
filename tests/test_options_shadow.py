"""The pure parts of the Phase 1 shadow study (scripts/options_shadow_study.py)."""

from __future__ import annotations

import math
import random
from datetime import datetime, timezone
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


def _ar1_market(steps: int, spread: float, drift_with_gap: float, seed: int = 5) -> shadow.Series:
    """P_Q a bounded random walk; the gap mid - P_Q an AR(1) that loses 20% an hour;
    both prices also pushed together against the gap's sign, as time and the
    underlying push them in the record."""
    rnd = random.Random(seed)
    s = _series([])
    s.meta["exp"] = T0 + (steps + 200) * 300.0
    phi = 0.8 ** (1.0 / 12.0)                    # per 5-minute step
    pq, g = 0.5, 0.0
    for i in range(steps):
        s.t.append(int(T0 + i * 300)); s.pq.append(pq)                                   # noqa: E702
        mid = pq + g
        s.bb.append(mid - spread / 2); s.ba.append(mid + spread / 2)                     # noqa: E702
        s.bs.append(100.0); s.as_.append(100.0); s.fl.append(""); s.F.append(None); s.iv.append(None)  # noqa: E702
        common = -drift_with_gap * (1.0 if g > 0 else -1.0)
        pq = min(0.8, max(0.2, pq + rnd.gauss(0.0, 0.003) + common))
        g = phi * g + rnd.gauss(0.0, 0.004)
    return s


def test_gap_closure_measures_the_gap_not_the_common_drift():
    s = _ar1_market(5000, 0.01, 0.002)
    (r,) = shadow.gap_closure({"m": s}, horizons_h=(1,))
    assert r["n"] == 5000 - 12
    assert r["gap"] == pytest.approx(-0.2, abs=0.08)           # 20% an hour, as generated
    assert r["pq"] < -0.05                                      # P_Q moved with the mid, away from it
    assert r["mid"] - r["pq"] == pytest.approx(r["gap"], abs=1e-9)
    assert r["half_life_h"] == pytest.approx(math.log(0.5) / math.log(0.8), rel=0.4)


def test_gap_closure_ignores_wide_books_and_the_last_hours():
    wide = _ar1_market(500, 0.10, 0.0)
    (r,) = shadow.gap_closure({"w": wide}, horizons_h=(1,))
    assert (r["n"], r["gap"], r["half_life_h"]) == (0, None, None)
    late = _ar1_market(500, 0.01, 0.0)
    late.meta["exp"] = T0 + 500 * 300.0 + 3 * H                # the last pairs end under 6 h out
    (r,) = shadow.gap_closure({"l": late}, horizons_h=(1,))
    ends_ok = [j for j in range(12, 500) if (late.meta["exp"] - (T0 + 300 * j)) / 3600 >= 6]
    assert r["n"] == len(ends_ok) == 453                         # 488 pairs, 35 end too late


def test_gap_table_splits_by_book_width_and_by_p_q():
    s = _series([(T0, 0.10, 0.11, 0.12, ""), (T0 + 300, 0.10, 0.08, 0.20, ""), (T0 + 600, 0.60, 0.56, 0.58, "")])
    w_rows, pq_rows = shadow.gap_table({s.meta["id"]: s})
    by_w = {r[0]: r for r in w_rows}
    assert (by_w["spread <= 2c"][1], by_w["spread > 5c"][1]) == (2, 1)
    assert by_w["spread > 5c"][2] == pytest.approx(4.0)                  # mid 0.14 vs 0.10
    by_pq = {r[0]: r for r in pq_rows}
    assert by_pq["P_Q 0.05-0.20"][1:3] == (1, pytest.approx(1.5))        # the wide book left out
    assert by_pq["P_Q 0.50-0.80"][2] == pytest.approx(-3.0)


def test_entry_shares_tell_a_bid_that_improves_the_book_from_one_under_it():
    s = _series([(T0, 0.45, 0.320, 0.360, ""),          # YES at 0.321 improves the 0.32 bid
                 (T0 + 300, 0.38, 0.320, 0.360, ""),    # fair - 4 c is under the bid on both sides
                 (T0 + 600, 0.45, 0.200, 0.360, ""),    # too wide to enter
                 (EXP - H, 0.45, 0.320, 0.360, "")])    # inside the cut-off
    assert shadow.entry_shares({s.meta["id"]: s}, sig.Params()) == {
        "eligible": 2, "maker at the best bid": 1, "maker under the bid": 1}


def test_best_bid_only_posts_no_bid_under_the_book():
    P = sig.Params().with_(budget_usdc=200.0)
    s = _series([(T0, 0.38, 0.320, 0.360, "")])
    assert shadow.simulate({s.meta["id"]: s}, {}, {}, P, now=T0 + H).maker_posts == 1
    assert shadow.simulate({s.meta["id"]: s}, {}, {}, P, now=T0 + H, at_top_only=True).maker_posts == 0


def test_best_bid_only_reprices_when_outbid():
    P = sig.Params().with_(budget_usdc=200.0)
    s = _series([(T0, 0.45, 0.320, 0.360, ""), (T0 + 300, 0.45, 0.330, 0.360, "")])
    assert shadow.simulate({s.meta["id"]: s}, {}, {}, P, now=T0 + H, at_top_only=True).maker_posts == 2
    assert shadow.simulate({s.meta["id"]: s}, {}, {}, P, now=T0 + H).maker_posts == 1   # keeps resting


def test_tails_only_skips_the_middle_of_the_ladder():
    P = sig.Params().with_(budget_usdc=200.0)
    middle = _series([(T0, 0.45, 0.320, 0.360, "")])
    assert shadow.simulate({middle.meta["id"]: middle}, {}, {}, P, now=T0 + H, tail=0.15).maker_posts == 0
    tail = _series([(T0, 0.10, 0.040, 0.060, "")])
    assert shadow.simulate({tail.meta["id"]: tail}, {}, {}, P, now=T0 + H, tail=0.15).maker_posts == 1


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


def _twin(rows, cid: str) -> shadow.Series:
    """Another market of the same coin and expiry."""
    s = _series(rows)
    s.meta.update(cid=cid, id=shadow.short_id(cid))
    return s


def test_resting_bids_count_against_the_per_expiry_cap():
    P = sig.Params().with_(budget_usdc=200.0)
    cid2 = "0x" + "ef" * 32
    rows = [(T0, 0.45, 0.320, 0.360, ""), (T0 + 300, 0.45, 0.320, 0.360, "")]
    a, b = _series(rows), _twin(rows, cid2)
    ser = {a.meta["id"]: a, b.meta["id"]: b}
    trades = {CID: [(T0 + 100, "Yes", 0.30)], cid2: [(T0 + 100, "Yes", 0.30)]}   # one move fills every bid
    two = shadow.simulate(ser, {}, trades, P, now=T0 + H)
    assert (two.maker_posts, two.maker_fills, two.open_end) == (2, 2, 2)
    one = shadow.simulate(ser, {}, trades, P.with_(max_per_expiry=1), now=T0 + H)
    assert (one.maker_posts, one.maker_fills, one.open_end) == (1, 1, 1)


def test_a_day_out_rule_cancels_a_bid_left_resting_inside_the_day():
    P = sig.Params().with_(budget_usdc=200.0)
    s = _series([(EXP - 24 * H - 300, 0.45, 0.320, 0.360, ""), (EXP - 24 * H + 300, 0.45, 0.320, 0.360, ""),
                 (EXP - 19 * H, 0.45, 0.320, 0.360, "")])
    trades = {CID: [(EXP - 20 * H, "Yes", 0.30)]}
    assert shadow.simulate({s.meta["id"]: s}, {}, trades, P, now=EXP - 18 * H).maker_fills == 1
    day = shadow.simulate({s.meta["id"]: s}, {}, trades, P, now=EXP - 18 * H, min_days=1.0)
    assert (day.maker_posts, day.maker_fills) == (1, 0)


def test_the_record_can_start_at_a_time(tmp_path):
    rec = shadow.Recorder(tmp_path, 0.0)
    meta = _series([]).meta
    rec.append_meta([meta])
    day = 86400
    for t in (T0, T0 + day, T0 + day + 600):
        rec.add("snap", {"t": int(t), "id": meta["id"], "pq": 0.4, "bb": 0.30, "ba": 0.32, "bs": 10, "as": 10,
                         "fl": "", "F": 46000.0, "iv": 1.2})
        rec.add("cycle", {"t": int(t), "rv": {}})
    rec.flush()
    series, cycles = shadow.load_record(tmp_path, 300)
    assert series[meta["id"]].t == [T0, T0 + day, T0 + day + 600] and len(cycles) == 3
    series, cycles = shadow.load_record(tmp_path, 300, since=T0 + day)
    assert series[meta["id"]].t == [T0 + day, T0 + day + 600]
    assert [c["t"] for c in cycles] == [T0 + day, T0 + day + 600]
    series, cycles = shadow.load_record(tmp_path, 300, until=T0 + day)
    assert series[meta["id"]].t == [T0] and [c["t"] for c in cycles] == [T0]
    e2 = datetime(2026, 12, 10, 20, tzinfo=timezone.utc).timestamp()
    assert shadow._since(shadow.E2_FIXED) == shadow._since("2026-12-10T21:00+01:00") == e2


def test_the_feed_gives_the_live_guard_the_same_prices():
    import json as _json

    from execution.options_guard import market_from, surface_from
    from strategy.options_markets import PriceMarket
    from strategy.options_pricer import SVI, Slice, Surface

    e1, e2 = EXP - 24 * H, EXP
    surf = Surface("BTC", [Slice(e1, 47100.0, SVI(0.0006, 0.002, -0.3, 0.01, 0.05)),
                           Slice(e2, 47200.0, SVI(0.0012, 0.003, -0.3, 0.01, 0.06))], 47000.0, T0)
    pm = PriceMarket(CID, "BTC above 46,000?", "BTC", "above", 46000.0, None, e2, "Y", "N", 0.01, 5.0, 0.01,
                     True, "s")
    gone = PriceMarket("0x" + "ee" * 32, "old", "BTC", "above", 46000.0, None, T0 - H, "Y", "N", 0.01, 5.0,
                       0.01, False, "s")
    payload = _json.loads(_json.dumps(shadow.feed_payload(T0, {"BTC": surf}, {"BTC": {e2: True, e1: False}},
                                                          [pm, gone])))
    row = payload["coins"]["BTC"]
    assert row["anom"] == [e2] and [m["cid"] for m in payload["markets"]] == [CID]
    back, m = surface_from("BTC", row), market_from(payload["markets"][0])
    assert m == pm
    assert back.prob_above(46000.0, e2) == pytest.approx(surf.prob_above(46000.0, e2), abs=1e-12)
    assert back.rescaled(47500.0, T0 + 60).prob_above(46000.0, e2) == pytest.approx(
        surf.rescaled(47500.0, T0 + 60).prob_above(46000.0, e2), abs=1e-12)


def test_without_exits_a_position_is_held_to_its_settlement():
    P = sig.Params().with_(budget_usdc=200.0)
    rows = [(T0, 0.20, 0.080, 0.090, ""), (T0 + 300, 0.20, 0.190, 0.200, ""), (T0 + 600, 0.20, 0.190, 0.200, "")]
    s = _series(rows)
    (tr,) = shadow.simulate({s.meta["id"]: s}, {CID: 1}, {}, P, now=EXP + H, allow_maker=False).trades
    assert tr["why"] == "take-profit"
    (tr,) = shadow.simulate({s.meta["id"]: s}, {CID: 1}, {}, P, now=EXP + H, allow_maker=False,
                            no_exits=True).trades
    assert tr["why"] == "resolution" and tr["closed"] == EXP


def test_path_stats_give_the_deepest_fall_and_the_worst_day():
    day = 86400.0
    trades = [{"pnl": 2.0, "closed": T0}, {"pnl": -1.5, "closed": T0 + 3600},
              {"pnl": -1.0, "closed": T0 + day}, {"pnl": 0.5, "closed": T0 + day + 60}]
    dd, worst = shadow.path_stats(trades)
    assert dd == pytest.approx(-2.5) and worst == pytest.approx(-0.5)
    assert shadow.path_stats([]) == (0.0, 0.0)


def test_every_variant_bids_at_the_top_only():
    base = shadow.LIVE_2026_12_13
    for name, (params, kw) in shadow.variant_set(base, base.with_(budget_usdc=47.0)).items():
        assert kw.get("at_top_only") is True, name
        assert isinstance(params, sig.Params), name
