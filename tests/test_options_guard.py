"""The live options guard (execution/options_guard.py) against a fake exchange, on real pricing."""

from __future__ import annotations

import asyncio
import datetime
import json
import os

import pytest

import risk.circuit_breaker as cb
from execution import options_guard as og
from strategy import options_signals as sig
from strategy.options_pricer import YEAR_S

NOW = 1_797_000_000.0
EXP = NOW + 48 * 3600.0
SPOT = 47_000.0
CID_A = "0x" + "aa" * 32
CID_B = "0x" + "bb" * 32
PARAMS = sig.Params().with_(budget_usdc=20.0, kelly_fraction=0.5, max_underlying_usdc=10.0)


def run(coro):
    return asyncio.run(coro)


def _row(built: float = NOW, spot: float = SPOT, anom=()) -> dict:
    T = (EXP - built) / YEAR_S
    return {"spot": spot, "built": built, "slices": [[EXP, spot, 0.6 ** 2 * T, 0.0, 0.0, 0.0, 0.1]],
            "anom": list(anom)}


def _meta(cid: str, strike: float, yes: str = "Y", no: str = "N") -> dict:
    return {"id": cid[:6], "cid": cid, "q": f"Will BTC be above {strike:,.0f} ({cid[2:6]})?", "coin": "BTC",
            "kind": "above", "lo": strike, "hi": None, "exp": EXP, "yes": yes, "no": no, "tick": 0.01,
            "min": 5.0, "fee": 0.01, "slug": "s", "neg": False}


def _pq(meta: dict, now: float = NOW) -> float:
    surf = og.surface_from("BTC", _row()).rescaled(SPOT, now)
    return og.market_from(meta).fair(surf)


def _strike_for(target: float) -> float:
    lo, hi = SPOT * 0.5, SPOT * 1.5                 # P(S > K) falls as K rises
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if _pq(_meta(CID_A, mid)) > target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


K93 = _strike_for(0.93)


def _write_feed(path, markets, built=NOW, spot=SPOT, anom=()):
    path.write_text(json.dumps({"t": built, "coins": {"BTC": _row(built, spot, anom)}, "markets": markets}))
    os.utime(path, (built, built))           # a rewrite within the same clock tick is still seen
    return path


def _raw(bid: float, ask: float, size: float = 100.0) -> dict:
    return {"bids": [{"price": bid, "size": size}, {"price": round(bid - 0.05, 2), "size": 500.0}],
            "asks": [{"price": ask, "size": size}, {"price": round(ask + 0.05, 2), "size": 500.0}]}


class FakeClient:
    def __init__(self, books: dict):
        self.books = books
        self.posted: list = []
        self.cancelled: list = []
        self.fills: list = []
        self.taken: list = []
        self.sold: list = []

    async def get_orderbooks(self, token_ids, chunk=100):
        return {t: self.books[t] for t in token_ids if t in self.books}

    async def post_maker_order(self, token_id, side, desired_price, size):
        oid = f"o{len(self.posted) + 1}"
        self.posted.append((token_id, side, desired_price, size, oid))
        return {"orderID": oid, "price": desired_price, "status": "live"}

    async def cancel_order(self, order_id):
        self.cancelled.append(order_id)
        return {"canceled": [order_id], "not_canceled": {}}

    async def fills_since(self, since):
        return [f for f in self.fills if f["ts"] >= since]

    async def post_order(self, token_id, side, price, size, _order_type="FOK"):
        self.taken.append((token_id, side, price, size, _order_type))
        return {"status": "matched", "making_amount": price * size, "taking_amount": size}

    async def unwind_leg(self, token_id, size, price=0.0):
        self.sold.append((token_id, size, price))
        return {"status": "matched", "making_amount": size, "taking_amount": size * price}


class Breaker:
    def __init__(self):
        self.booked: list = []
        self.until = None                   # a time while the daily loss limit pauses the buying

    def book_pnl(self, x):
        self.booked.append(x)

    def paused_until(self):
        return self.until


class Notifier:
    def __init__(self):
        self.sent: list = []

    async def notify(self, text, kind="info"):
        self.sent.append((kind, text))


def _guard(tmp_path, client, feed, *, params=PARAMS, dry_run=False, outcome=None, max_loss=6.0,
           from_wallet=False):
    async def spot(coins):
        return {"BTC": SPOT}

    async def info(cid):
        return {"conditionId": cid, "closed": False, "acceptingOrders": True, "enableOrderBook": True,
                "orderPriceMinTickSize": 0.01}

    async def settle(cid):
        return outcome

    return og.OptionsValueGuard(client, Breaker(), Notifier(), enabled=True, dry_run=dry_run, params=params,
                                feed_path=str(feed), state_path=str(tmp_path / "state.json"), coins=("BTC",),
                                max_loss=max_loss, budget_from_wallet=from_wallet, fetch_spot=spot,
                                fetch_info=info, fetch_outcome=settle)


def _setup(tmp_path, *metas, books=None):
    metas = metas or (_meta(CID_A, K93),)
    feed = _write_feed(tmp_path / "feed.json", list(metas))
    client = FakeClient(books or {m["yes"]: _raw(0.80, 0.83) for m in metas})
    return feed, client


def test_the_pricing_puts_the_test_market_at_93_percent():
    assert _pq(_meta(CID_A, K93)) == pytest.approx(0.93, abs=1e-6)


def test_bids_alone_at_the_top_where_fair_value_clears_the_edge(tmp_path):
    feed, client = _setup(tmp_path)
    g = _guard(tmp_path, client, feed)
    run(g.poll_once(now=NOW + 30))
    ((tok, side, price, size, _),) = client.posted
    assert (tok, side, price) == ("Y", "BUY", pytest.approx(0.81))          # best bid 0.80 + tick
    # Kelly 0.5 of 20 USDC on edge 0.925 - 0.81: 6.05 USDC, under the 10 USDC cap.
    assert size == pytest.approx(6.05 / 0.81, abs=0.02) and size >= 5
    assert g.committed() == pytest.approx(0.81 * size)
    assert client.taken == []                                                # 0.83 is not in the taker band


def test_no_bid_under_the_book(tmp_path):
    # Fair 0.925 - 4 c is 0.885: under a 0.89 best bid, so E1 would rest there; this guard does not.
    feed, client = _setup(tmp_path, books={"Y": _raw(0.89, 0.92)})
    run(_guard(tmp_path, client, feed).poll_once(now=NOW + 30))
    assert client.posted == []


def test_a_stale_feed_takes_the_bids_down(tmp_path):
    feed, client = _setup(tmp_path)
    g = _guard(tmp_path, client, feed)
    run(g.poll_once(now=NOW + 30))
    run(g.poll_once(now=NOW + og.OPTIONS_FEED_MAX_AGE_S + 60))
    assert client.cancelled == ["o1"] and g.committed() == 0.0 and len(client.posted) == 1


def test_an_outbid_bid_is_cancelled_then_posted_again_at_the_new_top(tmp_path):
    feed, client = _setup(tmp_path)
    g = _guard(tmp_path, client, feed)
    run(g.poll_once(now=NOW + 30))
    client.books["Y"] = _raw(0.82, 0.84)
    run(g.poll_once(now=NOW + 45))
    assert client.cancelled == ["o1"] and len(client.posted) == 1            # not in the same poll
    run(g.poll_once(now=NOW + 60))
    assert client.posted[1][2] == pytest.approx(0.83)


def test_a_fill_opens_a_position_at_the_bid_price(tmp_path):
    feed, client = _setup(tmp_path)
    g = _guard(tmp_path, client, feed)
    run(g.poll_once(now=NOW + 30))
    size = client.posted[0][3]
    client.fills.append({"order": "o1", "trade": "t1", "shares": size, "price": 0.81, "ts": NOW + 40})
    run(g.poll_once(now=NOW + 45))
    run(g.poll_once(now=NOW + 60))                                           # the same fill is not applied twice
    (p,) = g._positions.values()
    assert (p.side, p.mode, p.shares, p.cost) == ("YES", "maker", size, pytest.approx(0.81 * size))
    assert g._bids == {} and len(client.posted) == 1                         # one position a market


def _with_position(tmp_path, **kw):
    feed, client = _setup(tmp_path)
    g = _guard(tmp_path, client, feed, **kw)
    run(g.poll_once(now=NOW + 30))
    size = client.posted[0][3]
    client.fills.append({"order": "o1", "trade": "t1", "shares": size, "price": 0.81, "ts": NOW + 40})
    run(g.poll_once(now=NOW + 45))
    return feed, client, g, size


def test_take_profit_sells_at_the_bid_and_books_the_result(tmp_path):
    feed, client, g, size = _with_position(tmp_path)
    client.books["Y"] = _raw(0.89, 0.91)                                     # 0.89 - fee: 65% of the 11.5 c edge
    run(g.poll_once(now=NOW + 90))
    assert client.sold == [("Y", size, pytest.approx(0.89))]
    want = size * (0.89 - sig.taker_fee(0.89, 0.01)) - 0.81 * size
    assert g._breaker.booked == [pytest.approx(want)] and g._positions == {}
    run(g.poll_once(now=NOW + 120))
    assert len(client.posted) == 1                                           # no re-entry before the cool-down


def test_expected_value_negative_must_last_before_selling(tmp_path):
    feed, client = _setup(tmp_path, books={"Y": _raw(0.94, 0.96)})
    g = _guard(tmp_path, client, feed)
    g._positions[CID_A] = og.Position(cid=CID_A, title="t", coin="BTC", side="YES", token="Y", shares=10.0,
                                      cost=9.6, edge=0.04, opened=NOW, expiry=EXP, dirn=1, mode="maker",
                                      meta=_meta(CID_A, K93))
    run(g.poll_once(now=NOW + 30))                                           # bid 0.94 >= fair 0.93, at a loss
    assert client.sold == []
    later = NOW + og.OPTIONS_EV_PERSIST_S + 60
    _write_feed(feed, [_meta(CID_A, K93)], built=later - 30)
    run(g.poll_once(now=later))
    assert [s[0] for s in client.sold] == ["Y"]


def test_resting_bids_count_against_the_per_expiry_cap(tmp_path):
    a, b = _meta(CID_A, K93), _meta(CID_B, K93, yes="Y2", no="N2")
    wide = PARAMS.with_(max_underlying_usdc=20.0)
    feed, client = _setup(tmp_path, a, b)
    run(_guard(tmp_path, client, feed, params=wide).poll_once(now=NOW + 30))
    assert len(client.posted) == 2
    feed, client = _setup(tmp_path, a, b)
    run(_guard(tmp_path, client, feed, params=wide.with_(max_per_expiry=1)).poll_once(now=NOW + 30))
    assert len(client.posted) == 1


def test_a_position_held_to_the_end_is_settled_from_the_outcome(tmp_path):
    feed, client, g, size = _with_position(tmp_path, outcome=1.0)
    run(g.poll_once(now=EXP + og.OPTIONS_RESOLVE_AFTER_S + 60))
    assert g._positions == {} and g._breaker.booked == [pytest.approx(size * (1.0 - 0.81))]


def test_a_restart_cancels_the_bids_left_and_keeps_the_positions(tmp_path):
    a, b = _meta(CID_A, K93), _meta(CID_B, K93, yes="Y2", no="N2")
    feed, client = _setup(tmp_path, a, b)
    g = _guard(tmp_path, client, feed, params=PARAMS.with_(max_underlying_usdc=20.0))
    run(g.poll_once(now=NOW + 30))
    size = client.posted[0][3]
    client.fills.append({"order": "o1", "trade": "t1", "shares": size, "price": 0.81, "ts": NOW + 40})
    run(g.poll_once(now=NOW + 45))
    assert len(g._positions) == 1 and len(g._bids) == 1
    again = _guard(tmp_path, client, feed, params=PARAMS.with_(max_underlying_usdc=20.0))
    assert again.restore() == 1
    run(again.poll_once(now=NOW + 60))
    assert client.cancelled[0] == "o2"                                       # the bid left resting
    assert set(again._positions) == set(g._positions)


def test_the_loss_stop_cancels_the_bids_and_opens_nothing(tmp_path):
    a, b = _meta(CID_A, K93), _meta(CID_B, K93, yes="Y2", no="N2")
    feed, client = _setup(tmp_path, a, b)
    g = _guard(tmp_path, client, feed, params=PARAMS.with_(max_underlying_usdc=20.0), max_loss=1.0)
    run(g.poll_once(now=NOW + 30))
    size = client.posted[0][3]
    client.fills.append({"order": "o1", "trade": "t1", "shares": size, "price": 0.81, "ts": NOW + 40})
    run(g.poll_once(now=NOW + 45))
    client.books["Y"] = _raw(0.60, 0.63)                                     # marked at 0.60: -1.57
    run(g.poll_once(now=NOW + 60))
    assert g._stopped and g._bids == {} and "o2" in client.cancelled
    run(g.poll_once(now=NOW + 75))
    assert len(client.posted) == 2 and client.sold == []                    # nothing new; held, not dumped


def test_a_daily_loss_pause_stops_the_buying_and_nothing_else(tmp_path):
    a, b = _meta(CID_A, K93), _meta(CID_B, K93, yes="Y2", no="N2")
    feed, client = _setup(tmp_path, a, b)
    g = _guard(tmp_path, client, feed, params=PARAMS.with_(max_underlying_usdc=20.0))
    run(g.poll_once(now=NOW + 30))
    size = client.posted[0][3]
    client.fills.append({"order": "o1", "trade": "t1", "shares": size, "price": 0.81, "ts": NOW + 40})
    run(g.poll_once(now=NOW + 45))                                           # one held, one bid resting
    g._breaker.until = datetime.datetime(2026, 12, 26, 13, 2, tzinfo=datetime.timezone.utc)
    client.books["Y"] = _raw(0.89, 0.91)
    run(g.poll_once(now=NOW + 60))
    assert [s[0] for s in client.sold] == ["Y"]                              # the take-profit still sells
    assert client.cancelled == ["o2"] and g._bids == {}
    run(g.poll_once(now=NOW + 75))
    assert len(client.posted) == 2 and "not buying until 12-26 13:02 UTC" in g.summary()
    g._breaker.until = None
    run(g.poll_once(now=NOW + 90))
    assert len(client.posted) == 3 and client.posted[2][0] == "Y2"           # and buying goes on after it


@pytest.mark.parametrize("action, sold", [("pause", {"Y", "Y2"}), ("halt", {"Y"})])
def test_what_the_loss_that_reaches_the_daily_limit_leaves_unsold(tmp_path, monkeypatch, action, sold):
    monkeypatch.setattr(cb, "DAILY_LOSS_ACTION", action)
    monkeypatch.setattr(cb, "DAILY_LOSS_LIMIT", -1.0)
    a, b = _meta(CID_A, K93), _meta(CID_B, K93, yes="Y2", no="N2")
    feed, client = _setup(tmp_path, a, b, books={"Y": _raw(0.94, 0.96), "Y2": _raw(0.94, 0.96)})
    g = _guard(tmp_path, client, feed)
    g._breaker = cb.CircuitBreaker(starting_balance=500.0)
    for cid, meta in ((CID_A, a), (CID_B, b)):                               # each sale loses 1.03
        g._positions[cid] = og.Position(cid=cid, title=meta["q"], coin="BTC", side="YES", token=meta["yes"],
                                        shares=50.0, cost=48.0, edge=0.04, opened=NOW, expiry=EXP, dirn=1,
                                        mode="maker", meta=meta, ev_neg_since=NOW - og.OPTIONS_EV_PERSIST_S)
    if action == "halt":
        with pytest.raises(cb.CircuitBreakerTripped):
            run(g.poll_once(now=NOW + 30))
    else:
        run(g.poll_once(now=NOW + 30))
        assert g._breaker.paused_until() is not None
    assert {s[0] for s in client.sold} == sold and client.posted == []


def test_a_dry_run_sends_nothing(tmp_path):
    feed, client = _setup(tmp_path)
    g = _guard(tmp_path, client, feed, dry_run=True)
    run(g.poll_once(now=NOW + 30))
    assert client.posted == [] and g.committed() == 0.0


def test_venues_that_disagree_or_a_jumped_spot_keep_it_out(tmp_path):
    feed = _write_feed(tmp_path / "feed.json", [_meta(CID_A, K93)], anom=(EXP,))
    client = FakeClient({"Y": _raw(0.80, 0.83)})
    run(_guard(tmp_path, client, feed).poll_once(now=NOW + 30))
    assert client.posted == []
    feed = _write_feed(tmp_path / "feed.json", [_meta(CID_A, K93)], spot=SPOT * 1.03)
    run(_guard(tmp_path, client, feed).poll_once(now=NOW + 30))
    assert client.posted == []


class WalletClient(FakeClient):
    def __init__(self, books: dict, cash):
        super().__init__(books)
        self.cash = cash
        self.reads = 0

    async def collateral_balance(self):
        self.reads += 1
        return self.cash


def test_from_the_wallet_kelly_sizes_on_its_cash_less_the_reserve(tmp_path):
    feed = _write_feed(tmp_path / "feed.json", [_meta(CID_A, K93)])
    client = WalletClient({"Y": _raw(0.80, 0.83)}, cash=31.0)
    g = _guard(tmp_path, client, feed, params=PARAMS.with_(budget_usdc=100.0), from_wallet=True)
    run(g.poll_once(now=NOW + 30))
    assert g.bankroll() == pytest.approx(31.0 - og.OPTIONS_CASH_RESERVE_USDC)
    # Kelly 0.5 on edge 0.925 - 0.81 is 30.3% of the bankroll: 9.08 USDC on 30, under the 10 USDC cap.
    ((_, _, price, size, _),) = client.posted
    assert price == pytest.approx(0.81) and size == pytest.approx(0.3026 * 30.0 / 0.81, abs=0.03)
    assert "of 30.00 USDC" in g.summary()


def test_the_budget_caps_the_wallet_and_no_reading_means_no_bid(tmp_path):
    feed = _write_feed(tmp_path / "feed.json", [_meta(CID_A, K93)])
    capped = _guard(tmp_path, WalletClient({"Y": _raw(0.80, 0.83)}, cash=500.0), feed,
                    params=PARAMS.with_(budget_usdc=20.0), from_wallet=True)
    run(capped.poll_once(now=NOW + 30))
    assert capped.bankroll() == 20.0
    blind = WalletClient({"Y": _raw(0.80, 0.83)}, cash=None)
    g = _guard(tmp_path, blind, feed, params=PARAMS.with_(budget_usdc=100.0), from_wallet=True)
    run(g.poll_once(now=NOW + 30))
    assert g.bankroll() == 0.0 and blind.posted == [] and blind.reads == 1


def test_after_a_fill_the_wallet_is_read_again_once_it_has_settled(tmp_path):
    feed = _write_feed(tmp_path / "feed.json", [_meta(CID_A, K93)])
    client = WalletClient({"Y": _raw(0.80, 0.83)}, cash=31.0)
    g = _guard(tmp_path, client, feed, params=PARAMS.with_(budget_usdc=100.0), from_wallet=True)
    run(g.poll_once(now=NOW + 30))
    size = client.posted[0][3]
    client.fills.append({"order": "o1", "trade": "t1", "shares": size, "price": 0.81, "ts": NOW + 40})
    run(g.poll_once(now=NOW + 45))
    # The chain may not have settled the fill: the cash read before it and the
    # shares held then still make the bankroll; the fill is not counted twice.
    assert client.reads == 1 and len(g._positions) == 1 and g.bankroll() == pytest.approx(30.0)
    client.cash = 31.0 - 0.81 * size
    run(g.poll_once(now=NOW + 45 + og._CASH_SETTLE_S - 5))
    assert client.reads == 1
    run(g.poll_once(now=NOW + 45 + og._CASH_SETTLE_S + 5))
    assert client.reads == 2 and g.bankroll() == pytest.approx(30.0)


# ── exits through our own offers, and the lean cap ────────────────────────────

OWN = PARAMS.with_(exit_mode="maker")


class SettledClient(FakeClient):
    """Also knows what the wallet holds, and shows our own orders in the book as the exchange does."""

    def __init__(self, books: dict, held: float = 1e9):
        super().__init__(books)
        self.held = held
        self.refuse_cancel: set = set()

    async def share_balance(self, token_id):
        return self.held

    async def cancel_order(self, order_id):
        self.cancelled.append(order_id)
        if order_id in self.refuse_cancel:
            return {"canceled": [], "not_canceled": {order_id: "matched"}}
        return {"canceled": [order_id], "not_canceled": {}}

    def show(self, price: float, size: float) -> None:
        self.books["Y"]["asks"].append({"price": price, "size": size})


def _holding(tmp_path, bid=0.80, ask=0.86, side="YES", shares=10.0, cost=8.1, held=1e9, **kw):
    """A position on the books: YES is worth 0.93 by our price; `value` is 0.67 of that and 0.33 of the mid."""
    feed = _write_feed(tmp_path / "feed.json", [_meta(CID_A, K93)])
    client = SettledClient({"Y": _raw(bid, ask)}, held)
    g = _guard(tmp_path, client, feed, params=kw.pop("params", OWN), **kw)
    g._positions[CID_A] = og.Position(cid=CID_A, title="t", coin="BTC", side=side, token=side[0], shares=shares,
                                      cost=cost, edge=0.04, opened=NOW, expiry=EXP, dirn=1, mode="maker",
                                      meta=_meta(CID_A, K93))
    return client, g


def _posted(client):
    return [(t, s, round(p, 3), n) for t, s, p, n, _ in client.posted]


def test_own_offers_never_sell_into_the_bid(tmp_path):
    client, g = _holding(tmp_path, bid=0.94, ask=0.95)          # take-profit for the old exits; no room for an offer
    run(g.poll_once(now=NOW + 30))
    assert client.sold == [] and client.posted == [] and len(g._positions) == 1


def test_a_position_is_offered_a_tick_under_the_best_ask_when_that_beats_its_value(tmp_path):
    client, g = _holding(tmp_path, bid=0.90, ask=0.96)          # value 0.93: 0.95 is 2 c over it
    run(g.poll_once(now=NOW + 30))
    assert _posted(client) == [("Y", "SELL", 0.95, 10.0)]
    assert "1 offer(s)" in g.summary() and g.committed() == pytest.approx(8.1)
    client, g = _holding(tmp_path, bid=0.90, ask=0.94)          # value 0.927: 0.93 is not a cent over it
    run(g.poll_once(now=NOW + 30))
    assert client.posted == []


def test_the_no_side_reads_the_mirrored_book(tmp_path):
    client, g = _holding(tmp_path, bid=0.88, ask=0.93, side="NO", cost=0.8)     # NO: 0.07 bid, 0.12 asked
    run(g.poll_once(now=NOW + 30))                              # value 0.67 x 0.07 + 0.33 x 0.095 = 0.078
    assert _posted(client) == [("N", "SELL", 0.11, 10.0)]
    client.books["Y"]["bids"].append({"price": 0.89, "size": 10.0})             # our offer, in the YES book
    run(g.poll_once(now=NOW + 45))
    assert client.cancelled == [] and len(client.posted) == 1


def test_an_offer_does_not_follow_itself_but_follows_who_undercuts_it(tmp_path):
    client, g = _holding(tmp_path, bid=0.88, ask=0.97)          # value 0.928
    run(g.poll_once(now=NOW + 30))
    assert _posted(client)[-1][2] == 0.96
    client.show(0.96, 10.0)                                     # the book now has our own order on top
    run(g.poll_once(now=NOW + 45))
    assert client.cancelled == [] and len(client.posted) == 1
    client.show(0.95, 50.0)                                     # somebody under us: at once, in the same poll
    run(g.poll_once(now=NOW + 60))
    assert client.cancelled == ["o1"] and _posted(client)[-1][2] == 0.94
    client.books["Y"] = _raw(0.88, 0.93)                        # no longer worth selling: taken down, held
    run(g.poll_once(now=NOW + 75))
    assert client.cancelled == ["o1", "o2"] and len(client.posted) == 2 and g._offers == {}


def test_an_offer_moves_up_only_for_a_real_gap(tmp_path, monkeypatch):
    client, g = _holding(tmp_path, bid=0.88, ask=0.96)
    run(g.poll_once(now=NOW + 30))
    assert _posted(client)[-1][2] == 0.95
    monkeypatch.setattr(og, "_OFFER_RAISE", 0.015)
    client.books["Y"] = _raw(0.88, 0.97)                        # one tick of room: keep the place in the queue
    client.show(0.95, 10.0)
    run(g.poll_once(now=NOW + 45))
    assert client.cancelled == []
    client.books["Y"] = _raw(0.88, 0.98)
    client.show(0.95, 10.0)
    run(g.poll_once(now=NOW + 60))
    assert client.cancelled == ["o1"] and _posted(client)[-1][2] == 0.97


def test_a_filled_offer_books_the_sale_without_a_fee(tmp_path):
    client, g = _holding(tmp_path, bid=0.90, ask=0.96)
    run(g.poll_once(now=NOW + 30))
    client.fills.append({"order": "o1", "trade": "t1", "shares": 4.0, "price": 0.95, "ts": NOW + 40})
    run(g.poll_once(now=NOW + 45))
    (p,) = g._positions.values()
    assert p.shares == pytest.approx(6.0) and p.cost == pytest.approx(0.81 * 6)
    assert g._offers[CID_A].shares == pytest.approx(6.0) and len(client.posted) == 1       # the rest still rests
    client.fills.append({"order": "o1", "trade": "t2", "shares": 6.0, "price": 0.95, "ts": NOW + 50})
    run(g.poll_once(now=NOW + 60))
    run(g.poll_once(now=NOW + 75))                              # applied once
    assert g._positions == {} and g._offers == {}
    assert g._breaker.booked == [pytest.approx(4 * 0.14), pytest.approx(6 * 0.14)]
    assert g._closed[-1]["why"] == "own offer" and g._closed[-1]["realised"] == pytest.approx(1.4)
    assert [k for k, t in g._notifier.sent if "sold" in t] == ["trade", "trade"]


def test_an_offer_matched_before_its_cancel_is_not_offered_twice(tmp_path):
    client, g = _holding(tmp_path, bid=0.88, ask=0.97)
    run(g.poll_once(now=NOW + 30))
    client.refuse_cancel.add("o1")                              # matched a moment before we wanted it back
    client.books["Y"] = _raw(0.88, 0.95)
    run(g.poll_once(now=NOW + 45))
    assert client.cancelled == ["o1"] and len(client.posted) == 1
    client.fills.append({"order": "o1", "trade": "t1", "shares": 10.0, "price": 0.96, "ts": NOW + 44})
    run(g.poll_once(now=NOW + 60))
    assert g._positions == {} and len(client.posted) == 1 and g._breaker.booked == [pytest.approx(1.5)]


def test_what_nobody_takes_is_held_to_the_settlement(tmp_path):
    client, g = _holding(tmp_path, bid=0.88, ask=0.97, outcome=1.0)
    run(g.poll_once(now=NOW + 30))
    late = EXP - 1800                                           # half an hour to go, a coin flip by now: still held
    _write_feed(g._feed_path, [_meta(CID_A, K93)], built=late - 30)
    client.books["Y"] = _raw(0.50, 0.52)
    run(g.poll_once(now=late))
    assert client.sold == [] and len(g._positions) == 1 and g._marks[CID_A] == 0.50
    run(g.poll_once(now=EXP + og.OPTIONS_RESOLVE_AFTER_S + 60))
    assert g._positions == {} and g._offers == {} and g._breaker.booked == [pytest.approx(10 - 8.1)]


def test_an_offer_waits_for_the_shares_and_for_enough_of_them(tmp_path):
    client, g = _holding(tmp_path, bid=0.90, ask=0.96, held=0.0)
    run(g.poll_once(now=NOW + 30))                              # the buy has not settled on the chain
    assert client.posted == []
    client.held = 7.129
    run(g.poll_once(now=NOW + 45))
    assert _posted(client) == [("Y", "SELL", 0.95, 7.12)]
    client, g = _holding(tmp_path, bid=0.90, ask=0.96, shares=4.9, cost=4.0)
    run(g.poll_once(now=NOW + 30))                              # under the exchange's minimum order
    assert client.posted == []


def test_no_fresh_value_or_venues_that_disagree_take_the_offer_down(tmp_path):
    client, g = _holding(tmp_path, bid=0.90, ask=0.96)
    run(g.poll_once(now=NOW + 30))
    run(g.poll_once(now=NOW + og.OPTIONS_FEED_MAX_AGE_S + 60))
    assert client.cancelled == ["o1"] and g._offers == {}
    client, g = _holding(tmp_path, bid=0.90, ask=0.96)
    _write_feed(g._feed_path, [_meta(CID_A, K93)], anom=(EXP,))
    run(g.poll_once(now=NOW + 30))
    assert client.posted == []


def test_the_offers_go_on_when_the_buying_stops(tmp_path):
    client, g = _holding(tmp_path, bid=0.90, ask=0.96)
    g._stopped = "the result reached -15.00 USDC"
    g._breaker.until = datetime.datetime(2026, 12, 31, 13, 0, tzinfo=datetime.timezone.utc)
    run(g.poll_once(now=NOW + 30))
    assert _posted(client) == [("Y", "SELL", 0.95, 10.0)]


def test_a_restart_cancels_the_offer_left_and_reads_the_fills_of_the_time_between(tmp_path, monkeypatch):
    client, g = _holding(tmp_path, bid=0.90, ask=0.96)
    run(g.poll_once(now=NOW + 30))
    saved = json.loads(g._path.read_text())
    saved["saved_at"] = saved["fills_read"] = NOW + 30
    g._path.write_text(json.dumps(saved))
    back = NOW + 10 * 3600                                      # off for longer than a fill read looks back
    client.fills.append({"order": "o1", "trade": "t1", "shares": 10.0, "price": 0.95, "ts": NOW + 600})
    _write_feed(g._feed_path, [_meta(CID_A, K93)], built=back - 30)
    monkeypatch.setattr(og.time, "time", lambda: back)
    again = _guard(tmp_path, client, g._feed_path, params=OWN)
    assert again.restore() == 1
    run(again.poll_once(now=back))
    assert client.cancelled == ["o1"] and again._positions == {}
    assert again._breaker.booked == [pytest.approx(1.4)]


def test_a_dry_run_offers_nothing(tmp_path):
    client, g = _holding(tmp_path, bid=0.90, ask=0.96, dry_run=True)
    run(g.poll_once(now=NOW + 30))
    assert client.posted == [] and g._offers == {}


K50 = _strike_for(0.50)


def test_the_lean_cap_cuts_a_bet_that_leans_with_the_book_and_lets_one_against_it_through(tmp_path):
    wide = PARAMS.with_(budget_usdc=60.0, max_underlying_usdc=60.0, max_per_expiry=9)
    up, up2, low = _meta(CID_A, K50), _meta(CID_B, K50 * 1.0001, "Y2", "N2"), _meta("0x" + "cc" * 32, K50 * 0.9999, "Y3", "N3")
    each = sig.lean_per_share("BTC", K50, None, SPOT, 0.6, 48.0)
    books = {"Y": _raw(0.38, 0.42), "Y2": _raw(0.38, 0.42), "Y3": _raw(0.58, 0.62)}      # YES cheap twice, NO cheap once
    feed, free = _setup(tmp_path, up, up2, low, books=dict(books))
    run(_guard(tmp_path, free, feed, params=wide).poll_once(now=NOW + 30))
    sizes = {t: n for t, _, _, n, _ in free.posted}
    assert set(sizes) == {"Y", "Y2", "N3"}
    cap = each * (sizes["Y"] + 6.0)                             # room for the first bet and six shares more
    feed, client = _setup(tmp_path, up, up2, low, books=dict(books))
    g = _guard(tmp_path, client, feed, params=wide.with_(max_lean_usdc=cap))
    run(g.poll_once(now=NOW + 30))
    got = {t: n for t, _, _, n, _ in client.posted}
    assert got["Y"] == sizes["Y"] and got["Y2"] == pytest.approx(6.0, abs=0.1)
    assert got["N3"] == sizes["N3"]                             # leans the other way: untouched
    assert abs(g.lean()) <= cap + 1e-6 and f"of {cap:.2f} per 1%" in g.summary()


def test_the_lean_of_an_ended_market_no_longer_takes_room(tmp_path):
    client, g = _holding(tmp_path, params=OWN.with_(max_lean_usdc=1.0))
    run(g.poll_once(now=NOW + 30))
    assert g.lean() > 0.0
    run(g.poll_once(now=EXP + 30))                              # waiting for the settlement
    assert len(g._positions) == 1 and g.lean() == 0.0


def test_offers_are_off_the_book_before_the_outcome_is_known(tmp_path):
    client, g = _holding(tmp_path, bid=0.50, ask=0.99, side="NO", cost=0.4)     # NO is worth little and asked 0.50
    run(g.poll_once(now=NOW + 30))
    assert _posted(client) == [("N", "SELL", 0.49, 10.0)]
    late = EXP - og._OFFER_END_S - 20
    _write_feed(g._feed_path, [_meta(CID_A, K93)], built=late - 30)
    run(g.poll_once(now=late))
    assert client.cancelled == []

    async def down(order_id):
        raise RuntimeError("exchange unreachable")
    works, client.cancel_order = client.cancel_order, down
    run(g.poll_once(now=late + 30))
    assert len(g._offers) == 1                                  # not cancelled: tried again until it is
    client.cancel_order = works
    run(g.poll_once(now=late + 45))
    assert client.cancelled == ["o1"] and g._offers == {}
    run(g.poll_once(now=late + 60))
    assert len(client.posted) == 1                              # and no new one


def test_shares_bought_after_an_offer_was_made_are_offered_too(tmp_path):
    client, g = _holding(tmp_path, bid=0.90, ask=0.96, shares=6.0, cost=4.86)
    run(g.poll_once(now=NOW + 30))
    g._orders["late"] = {"cid": CID_A, "side": "YES", "token": "Y", "price": 0.81, "posted": NOW, "meta": _meta(CID_A, K93)}
    client.fills.append({"order": "late", "trade": "t1", "shares": 4.0, "price": 0.81, "ts": NOW + 40})
    client.show(0.95, 6.0)
    run(g.poll_once(now=NOW + 45))                              # the rest of our bid was hit
    assert client.cancelled == ["o1"]
    assert _posted(client) == [("Y", "SELL", 0.95, 6.0), ("Y", "SELL", 0.95, 10.0)]


def test_a_remainder_too_small_to_post_again_keeps_its_offer(tmp_path):
    client, g = _holding(tmp_path, bid=0.88, ask=0.97)          # value 0.928
    run(g.poll_once(now=NOW + 30))
    client.fills.append({"order": "o1", "trade": "t1", "shares": 7.0, "price": 0.96, "ts": NOW + 40})
    client.books["Y"] = _raw(0.88, 0.95)                        # undercut, three shares left
    run(g.poll_once(now=NOW + 45))
    assert client.cancelled == [] and g._offers[CID_A].shares == pytest.approx(3.0)
    _write_feed(g._feed_path, [_meta(CID_A, _strike_for(0.99))])
    g._positions[CID_A].meta = _meta(CID_A, _strike_for(0.99))
    client.books["Y"] = _raw(0.96, 0.98)                        # now worth more than it asks
    run(g.poll_once(now=NOW + 60))
    assert client.cancelled == ["o1"] and g._offers == {}


def test_after_a_silent_trade_feed_the_fills_are_read_from_where_they_stopped(tmp_path, monkeypatch):
    client, g = _holding(tmp_path, bid=0.90, ask=0.96)
    g._fills_read = NOW
    run(g.poll_once(now=NOW + 30))
    asked: list = []

    async def feed(since, answers=[None, []]):
        asked.append(since)
        return answers.pop(0) if answers else []
    client.fills_since = feed
    run(g.poll_once(now=NOW + 9 * 3600))                        # nothing answered
    run(g.poll_once(now=NOW + 9 * 3600 + 15))
    run(g.poll_once(now=NOW + 9 * 3600 + 30))
    assert asked[0] == asked[1] == pytest.approx(NOW + 30 - 120)                # back to the order itself
    assert asked[2] == pytest.approx(NOW + 9 * 3600 + 30 - og._FILL_WINDOW_S)


def test_the_leans_survive_a_restart(tmp_path):
    client, g = _holding(tmp_path, params=OWN.with_(max_lean_usdc=1.0))
    run(g.poll_once(now=NOW + 30))
    again = _guard(tmp_path, client, tmp_path / "none.json", params=OWN.with_(max_lean_usdc=1.0))
    again.restore()
    assert again.lean() == pytest.approx(g.lean()) and again.lean() > 0.0
