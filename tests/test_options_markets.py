"""Which crypto price markets the options module prices (strategy/options_markets.py)."""

from __future__ import annotations

import json
from datetime import datetime, timezone

import pytest

from strategy.options_markets import parse_market, select, settlement_ts

_ABOVE_RULES = (
    'This market will resolve to "Yes" if the Binance 1 minute candle for {pair} closing at '
    '12:00 in the ET timezone (noon) on the date specified in the title has a final "Close" '
    'price higher than the price specified in the title. Otherwise, this market will resolve to "No".'
)
_BRACKET_RULES = (
    'This market will resolve according to the final "Close" price of the Binance 1 minute candle '
    'for {pair} closing at 12:00 in the ET timezone (noon) on the date specified in the title.\n\n'
    'If the reported value falls exactly between two brackets, then this market will resolve to '
    'the higher range bracket.'
)


def _market(question: str, end: str = "2026-12-07T17:00:00Z", pair: str = "BTC/USDT",
            rules: str = _ABOVE_RULES, **kw) -> dict:
    m = {
        "conditionId": "0x" + "ab" * 32, "question": question, "endDate": end,
        "description": rules.format(pair=pair), "outcomes": json.dumps(["Yes", "No"]),
        "clobTokenIds": json.dumps(["111", "222"]), "orderPriceMinTickSize": 0.001,
        "orderMinSize": 5, "feeSchedule": {"exponent": 1, "rate": 0.01, "takerOnly": True},
        "feesEnabled": True, "negRisk": False, "active": True, "closed": False,
        "acceptingOrders": True, "resolutionSource": "https://www.binance.com/en/trade/BTC_USDT",
    }
    m.update(kw)
    return m


def test_an_above_market_settles_at_noon_new_york_time():
    pm, why = parse_market(_market("Will the price of Bitcoin be above $48,000 on December 7?"))
    assert why == "" and pm is not None
    assert (pm.coin, pm.kind, pm.lo, pm.hi) == ("BTC", "above", 48000.0, None)
    assert datetime.fromtimestamp(pm.expiry_ts, timezone.utc) == datetime(2026, 12, 7, 17, tzinfo=timezone.utc)
    assert (pm.yes_token, pm.no_token, pm.fee_rate, pm.tick, pm.min_size) == ("111", "222", 0.01, 0.001, 5.0)


def test_noon_in_summer_is_16_utc():
    ts = settlement_ts("July", 7, 12, 0, datetime(2026, 7, 7, 16, tzinfo=timezone.utc).timestamp())
    assert datetime.fromtimestamp(ts, timezone.utc).hour == 16


def test_a_december_title_ending_in_january_takes_the_nearest_year():
    near = datetime(2027, 1, 1, 0, tzinfo=timezone.utc).timestamp()
    ts = settlement_ts("December", 31, 12, 0, near)
    assert datetime.fromtimestamp(ts, timezone.utc).year == 2026


@pytest.mark.parametrize("question,lo,hi", [
    ("Will the price of Bitcoin be between $52,000 and $54,000 on December 7?", 52000.0, 54000.0),
    ("Will the price of Bitcoin be less than $52,000 on December 7?", None, 52000.0),
    ("Will the price of Bitcoin be greater than $70,000 on December 7?", 70000.0, None),
])
def test_brackets(question, lo, hi):
    pm, why = parse_market(_market(question, rules=_BRACKET_RULES, negRisk=True))
    assert why == ""
    assert (pm.kind, pm.lo, pm.hi, pm.neg_risk) == ("bracket", lo, hi, True)


def test_xrp_strikes_keep_their_decimals():
    pm, _ = parse_market(_market("Will the price of XRP be above $0.70 on December 9?",
                                 end="2026-12-09T17:00:00Z", pair="XRP/USDT"))
    assert (pm.coin, pm.lo) == ("XRP", 0.70)


@pytest.mark.parametrize("market,reason", [
    (_market("Will the price of Bitcoin be above $48,000 on December 7?", pair="ETH/USDT"),
     "rules settle on ETH/USDT"),
    (_market("Will the price of Bitcoin be above $48,000 on December 7?", end="2026-12-07T12:00:00Z"),
     "disagrees with the rules"),
    (_market("Will the price of Bitcoin be above $48,000 on December 7?",
             rules="Resolves by the Chainlink BTC/USD data stream at 12:00 ET."),
     "Binance 1-minute candle"),
    (_market("Will the price of Bitcoin be above $48,000 on December 7?",
             resolutionSource="https://data.chain.link/streams/btc-usd"), "resolution source"),
    (_market("Will the price of Bitcoin be above $48,000 on December 7?", rules=_BRACKET_RULES),
     "higher than"),
    (_market("Will the price of Bitcoin be between $52,000 and $54,000 on December 7?"),
     "boundary"),
    (_market("Will the price of Bitcoin be above $48,000 on December 6, 9AM ET?"), "not a daily"),
    (_market("Will Bitcoin reach $60,000 in December?"), "not a daily"),
    (_market("Bitcoin Up or Down on December 7?"), "not a daily"),
    (_market("Will the price of Bitcoin be above $48,000 on December 7?", feesEnabled=None,
             feeSchedule=None), "fee"),
])
def test_ambiguous_or_foreign_rules_are_refused(market, reason):
    pm, why = parse_market(market)
    assert pm is None
    assert reason in why


def test_select_applies_the_window_and_counts_refusals():
    now = datetime(2026, 12, 6, 14, tzinfo=timezone.utc).timestamp()
    events = [{"slug": "bitcoin-above-on-december-7-2026", "markets": [
        _market("Will the price of Bitcoin be above $48,000 on December 7?"),
        _market("Will the price of Bitcoin be above $50,000 on December 7?", closed=True),
        _market("Will the price of Bitcoin be above $52,000 on December 7?", pair="ETH/USDT"),
    ]}, {"slug": "far", "markets": [
        _market("Will the price of Bitcoin be above $48,000 on January 30?", end="2027-01-30T17:00:00Z"),
    ]}]
    got, refused = select(events, now, min_days=0.0, max_days=30.0)
    assert [m.lo for m in got] == [48000.0]
    assert got[0].event_slug == "bitcoin-above-on-december-7-2026"
    assert refused == {"rules settle on ETH/USDT, not BTC/USDT": 1}


def test_fair_value_comes_from_the_surface():
    class Stub:
        def prob_above(self, K, t):
            return {48000.0: 0.26, 50000.0: 0.08}[K]

        def prob_between(self, lo, hi, t):
            return 0.26 - 0.08

    above, _ = parse_market(_market("Will the price of Bitcoin be above $48,000 on December 7?"))
    bracket, _ = parse_market(_market("Will the price of Bitcoin be between $48,000 and $50,000 on December 7?",
                                      rules=_BRACKET_RULES))
    assert above.fair(Stub()) == 0.26
    assert bracket.fair(Stub()) == pytest.approx(0.18)
