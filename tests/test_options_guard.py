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
