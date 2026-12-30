"""The E1 trading rules (strategy/options_signals.py)."""

from __future__ import annotations

import pytest

from strategy.options_signals import (
    Book, Entry, Exposure, Params, direction, entries, exit_ask, exit_decision, kelly_fraction,
    lean_per_share, lean_room_shares, maker_price, needs_requote, room_usdc, size_shares, taker_fee,
    token_value, vrp_buffer,
)

P = Params()


def test_the_no_book_is_the_yes_book_mirrored():
    yes = Book(bid=0.125, ask=0.132, bid_size=100, ask_size=40, tick=0.001)
    no = yes.mirrored()
    assert (no.bid, no.ask, no.bid_size, no.ask_size) == (0.868, 0.875, 40, 100)
    assert no.mirrored() == yes


def test_the_crypto_taker_fee_is_a_quarter_cent_at_even_odds():
    assert taker_fee(0.5, 0.01) == pytest.approx(0.0025)
    assert taker_fee(0.9, 0.01) == pytest.approx(0.0009)
    assert taker_fee(0.0, 0.01) == 0.0 and taker_fee(1.0, 0.01) == 0.0


def test_the_vrp_buffer_is_bigger_for_a_longshot():
    assert vrp_buffer(0.9, P) == pytest.approx(P.vrp_buffer)
    assert vrp_buffer(0.1, P) == pytest.approx(P.vrp_buffer + P.vrp_longshot_extra)


def test_the_maker_price_improves_the_bid_but_keeps_the_edge_and_never_crosses():
    book = Book(bid=0.30, ask=0.36, tick=0.01)
    assert maker_price(0.50, book, 0.04) == pytest.approx(0.31)     # best bid + tick
    assert maker_price(0.33, book, 0.04) == pytest.approx(0.29)     # fair - edge, under the bid
    tight = Book(bid=0.30, ask=0.31, tick=0.01)
    assert maker_price(0.60, tight, 0.04) == pytest.approx(0.30)    # never at the ask
    assert maker_price(0.04, Book(bid=None, ask=0.05, tick=0.01), 0.04) is None


def test_a_cheap_yes_is_bought_and_a_dear_yes_is_sold_as_no():
    fee = 0.01
    # Options say 0.42; the book sells YES at 0.33: YES as maker and as taker (no band).
    got = entries(0.42, Book(bid=0.32, ask=0.33, tick=0.001), fee, P.with_(taker_band=0.5))
    sides = {(e.side, e.mode) for e in got}
    assert ("YES", "maker") in sides and ("YES", "taker") in sides
    best = got[0]
    assert best.side == "YES"
    assert best.edge == pytest.approx(0.42 - vrp_buffer(0.42, P) - best.cost)
    taker = next(e for e in got if e.mode == "taker")
    assert taker.cost == pytest.approx(0.33 + 0.01 * 0.33 * 0.67)
    # 2026-12-06, BTC > 50k on Dec 7: options 0.081, book 0.125 / 0.132. NO clears
    # the 4 c maker edge (bid 0.869) but not the 5 c taker edge (3.8 c after fee).
    got = entries(0.081, Book(bid=0.125, ask=0.132, tick=0.001), fee, P.with_(taker_band=0.5))
    best = got[0]
    assert (best.side, best.mode) == ("NO", "maker")
    assert best.price == pytest.approx(0.869)
    assert not any(e.mode == "taker" for e in got)
    # A deeper mispricing is a NO taker at the mirrored ask.
    got = entries(0.06, Book(bid=0.125, ask=0.132, tick=0.001), fee, P.with_(taker_band=0.5))
    assert any(e.side == "NO" and e.mode == "taker" and e.price == pytest.approx(0.875) for e in got)


def test_the_taker_band_and_the_spread_gate():
    fee = 0.01
    mid_price = entries(0.40, Book(bid=0.32, ask=0.33), fee, P)
    assert not any(e.mode == "taker" for e in mid_price)        # 0.33 is inside the default band
    edge_price = entries(0.20, Book(bid=0.09, ask=0.10), fee, P)
    assert any(e.mode == "taker" for e in edge_price)           # 0.10 <= 0.15
    assert entries(0.40, Book(bid=0.20, ask=0.33), fee, P) == []  # spread 0.13 > 0.05


def test_kelly_and_sizing_respect_caps_and_exchange_minimums():
    assert kelly_fraction(0.6, 0.5) == pytest.approx(0.2)
    assert kelly_fraction(0.4, 0.5) == 0.0
    e = Entry("NO", "taker", 0.875, 0.876, 0.919, 0.03)
    shares = size_shares(e, bankroll=100.0, params=P, room_usdc=100.0)
    f = P.kelly_fraction * kelly_fraction(0.919 - vrp_buffer(0.919, P), 0.876)
    assert shares == pytest.approx(int(f * 100.0 / 0.876 * 100) / 100.0)
    assert shares >= P.min_shares
    assert size_shares(e, 44.0, P, room_usdc=100.0) == 0.0           # Kelly on 44 USDC: 3 shares < 5
    assert size_shares(e, 100.0, P, room_usdc=2.0) == 0.0            # 2 USDC buys < 5 shares
    big = size_shares(Entry("YES", "maker", 0.30, 0.30, 0.60, 0.25), 1000.0, P, 100.0)
    assert big * 0.30 <= P.max_pos_usdc + 1e-9


def test_direction_makes_a_ladder_one_bet():
    assert direction("above", "YES", 50000.0, None, 46000.0) == 1
    assert direction("above", "NO", 50000.0, None, 46000.0) == -1
    assert direction("bracket", "YES", 48000.0, 50000.0, 46000.0) == 1
    assert direction("bracket", "YES", 40000.0, 42000.0, 46000.0) == -1
    assert direction("bracket", "YES", None, 42000.0, 46000.0) == -1
    assert direction("bracket", "NO", 48000.0, None, 46000.0) == -1
    assert direction("bracket", "YES", 45000.0, 47000.0, 46000.0) == 0


def test_room_applies_the_direction_cap_the_budget_and_strikes_per_expiry():
    exp = 1_796_600_000.0
    open_ = [Exposure("BTC", 1, exp, 12.0), Exposure("ETH", -1, exp + 86400, 30.0)]
    assert room_usdc(open_, "BTC", 1, exp + 86400, P) == pytest.approx(8.0)     # 20 - 12
    assert room_usdc(open_, "BTC", -1, exp + 86400, P) == pytest.approx(8.0)    # budget 50 - 42
    two = open_ + [Exposure("BTC", -1, exp, 1.0)]
    assert room_usdc(two, "BTC", -1, exp, P) == 0.0                              # 2 on this expiry


def test_a_resting_bid_follows_fair_value():
    book = Book(bid=0.30, ask=0.36, tick=0.01)
    assert not needs_requote(0.400, 0.402, 0.31, book, P)
    assert needs_requote(0.400, 0.406, 0.31, book, P)          # fair moved half a cent
    assert needs_requote(0.400, 0.404, 0.37, book, P)          # edge no longer cleared


def test_exits_take_profit_and_leave_on_negative_ev():
    fee = 0.01
    # Bought YES at 0.33 with a 7 c edge; at 0.38 the bid returns 5 c of 7: > 65%.
    assert exit_decision(0.33, 0.07, 0.40, 0.38, fee, 30.0, P) == (True, "take-profit")
    assert exit_decision(0.33, 0.07, 0.40, 0.35, fee, 30.0, P).exit is False
    # Fair fell to 0.30 and the bid is 0.31: holding is worth less than selling.
    call = exit_decision(0.33, 0.07, 0.30, 0.31, fee, 30.0, P)
    assert call.exit and call.reason == "ev-negative"
    # Gap closed at a small gain below the capture threshold.
    assert exit_decision(0.33, 0.07, 0.34, 0.345, fee, 30.0, P).reason == "fair-reached"


def test_near_expiry_certain_tokens_are_held_and_coin_flips_sold():
    fee = 0.01
    assert exit_decision(0.80, 0.05, 0.95, 0.94, fee, 3.0, P) == (False, "hold to resolution")
    assert exit_decision(0.40, 0.05, 0.50, 0.49, fee, 3.0, P) == (True, "coin-flip")
    assert exit_decision(0.40, 0.05, 0.50, 0.40, fee, 3.0, P).exit is False


def test_more_maker_ticks_rest_further_ahead_but_keep_the_edge_and_stay_a_maker():
    book = Book(bid=0.30, ask=0.40, tick=0.01)
    assert maker_price(0.45, book, 0.04) == pytest.approx(0.31)
    assert maker_price(0.45, book, 0.04, ticks=5) == pytest.approx(0.35)
    assert maker_price(0.45, book, 0.04, ticks=50) == pytest.approx(0.39)    # one tick under the ask
    assert maker_price(0.40, book, 0.04, ticks=50) == pytest.approx(0.36)    # fair - edge
    yes = Book(bid=0.50, ask=0.55, tick=0.01)                                  # within the 5 c spread gate
    (e,) = [x for x in entries(0.70, yes, 0.01, P.with_(maker_ticks=3)) if x.side == "YES" and x.mode == "maker"]
    assert e.price == pytest.approx(0.53)


def test_the_end_mode_decides_the_last_hours():
    fee = 0.01
    hold, rules = P.with_(end_mode="hold"), P.with_(end_mode="rules")
    # 3 h out, a coin flip whose bid sits at fair value.
    assert exit_decision(0.40, 0.05, 0.50, 0.49, fee, 3.0, P) == (True, "coin-flip")
    assert exit_decision(0.40, 0.05, 0.50, 0.49, fee, 3.0, hold) == (False, "hold to resolution")
    assert exit_decision(0.40, 0.05, 0.50, 0.49, fee, 3.0, rules) == (True, "take-profit")
    # Holding keeps even a bid above fair value; the usual rules sell there.
    assert exit_decision(0.40, 0.05, 0.50, 0.55, fee, 3.0, hold).exit is False
    assert exit_decision(0.60, 0.05, 0.50, 0.52, fee, 3.0, rules) == (True, "ev-negative")
    # Before the last hours the mode changes nothing.
    assert exit_decision(0.40, 0.05, 0.50, 0.49, fee, 30.0, hold) == (True, "take-profit")


def test_the_end_mode_and_the_maker_ticks_are_switches(monkeypatch):
    monkeypatch.setenv("OPTIONS_END_MODE", " Hold ")
    monkeypatch.setenv("OPTIONS_MAKER_TICKS", "3")
    p = Params.from_env()
    assert (p.end_mode, p.maker_ticks) == ("hold", 3)
    monkeypatch.setenv("OPTIONS_MAKER_TICKS", "0")
    assert Params.from_env().maker_ticks == 1
    monkeypatch.setenv("OPTIONS_END_MODE", "sometimes")
    with pytest.raises(ValueError):
        Params.from_env()


def test_a_token_is_worth_part_our_price_part_the_market():
    book = Book(bid=0.80, ask=0.84, tick=0.01)
    assert token_value(0.90, book, 0.67) == pytest.approx(0.67 * 0.90 + 0.33 * 0.82)
    assert token_value(0.90, book, 1.0) == pytest.approx(0.90) and token_value(0.90, book, 0.0) == pytest.approx(0.82)
    assert token_value(0.90, Book(bid=None, ask=0.84), 0.67) is None


def test_the_offer_is_alone_at_the_best_ask_and_over_the_value():
    book = Book(bid=0.80, ask=0.84, tick=0.01)
    assert exit_ask(0.82, book, 0.01) == pytest.approx(0.83)        # exactly value + 1 c
    assert exit_ask(0.821, book, 0.01) is None                      # not worth it: held
    assert exit_ask(0.50, Book(bid=0.83, ask=0.84, tick=0.01), 0.01) is None    # a tick under the ask is the bid
    assert exit_ask(0.50, Book(bid=0.80, ask=None, tick=0.01), 0.01) is None
    assert exit_ask(0.50, Book(bid=None, ask=0.84, tick=0.01), 0.01) == pytest.approx(0.83)


def test_the_lean_is_the_slope_of_the_probability():
    from strategy.options_pricer import norm_cdf
    import math
    s = 0.6 * math.sqrt(24 / 24 / 365)

    def above(f, k):
        return norm_cdf(math.log(f / k) / s - s / 2)
    bump = (above(48_000 * 1.001, 47_000) - above(48_000, 47_000)) / 0.1
    assert lean_per_share("BTC", 47_000, None, 48_000, 0.6, 24) == pytest.approx(bump, rel=0.02)
    # A bracket is the lower strike less the upper, "below" loses when the coin rises.
    a, b = (lean_per_share("BTC", k, None, 48_000, 0.6, 24) for k in (47_000, 49_000))
    assert lean_per_share("BTC", 47_000, 49_000, 48_000, 0.6, 24) == pytest.approx(a - b)
    assert lean_per_share("BTC", None, 47_000, 48_000, 0.6, 24) == pytest.approx(-a)
    assert lean_per_share("ETH", 47_000, None, 48_000, 0.6, 24) == pytest.approx(1.15 * a)    # ETH moves further
    assert lean_per_share("BTC", 47_000, None, 48_000, 0.6, 0.0) == lean_per_share("BTC", 47_000, None, 48_000, 0.6, 0.25)
    assert lean_per_share("BTC", 47_000, None, 0.0, 0.6, 24) == 0.0


def test_the_lean_cap_leaves_room_against_the_book():
    assert lean_room_shares(0.0, 0.05, 1.0) == pytest.approx(20)
    assert lean_room_shares(0.6, 0.05, 1.0) == pytest.approx(8)     # the same way: what is left
    assert lean_room_shares(0.6, -0.05, 1.0) == pytest.approx(32)   # against it: through zero to the other side
    assert lean_room_shares(1.4, 0.05, 1.0) == 0.0                  # already over: only against
    assert lean_room_shares(1.4, 0.0, 1.0) == float("inf")


def test_the_exit_mode_the_weight_and_the_lean_cap_are_switches(monkeypatch):
    for name in ("OPTIONS_EXIT_MODE", "OPTIONS_EXIT_EDGE", "OPTIONS_FAIR_WEIGHT", "OPTIONS_MAX_LEAN_USDC"):
        monkeypatch.delenv(name, raising=False)
    d = Params.from_env()
    assert (d.exit_mode, d.exit_edge, d.fair_weight, d.max_lean_usdc) == ("taker", 0.01, 0.67, 0.0)
    monkeypatch.setenv("OPTIONS_EXIT_MODE", "Maker")
    monkeypatch.setenv("OPTIONS_EXIT_EDGE", "0.02")
    monkeypatch.setenv("OPTIONS_FAIR_WEIGHT", "1.5")
    monkeypatch.setenv("OPTIONS_MAX_LEAN_USDC", "1")
    p = Params.from_env()
    assert (p.exit_mode, p.exit_edge, p.fair_weight, p.max_lean_usdc) == ("maker", 0.02, 1.0, 1.0)
    monkeypatch.setenv("OPTIONS_EXIT_MODE", "market")
    with pytest.raises(ValueError):
        Params.from_env()
