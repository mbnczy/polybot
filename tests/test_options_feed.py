"""Venue payloads -> normalised option quotes (core/options_feed.py), on recorded shapes."""

from __future__ import annotations

import math
from datetime import datetime, timezone

import pytest

from core.options_feed import (
    parse_binance, parse_bybit, parse_deribit, parse_okx, realized_vol, venue_ratios,
)
from strategy.options_pricer import YEAR_S, black76

NOW = datetime(2026, 12, 6, 14, 0, tzinfo=timezone.utc).timestamp()
EXP = datetime(2026, 12, 11, 8, 0, tzinfo=timezone.utc).timestamp()
T = (EXP - NOW) / YEAR_S


def _deribit_row(name: str, F: float, K: float, call: bool, bid_iv: float, ask_iv: float,
                 inverse: bool = True) -> dict:
    def px(iv):
        usd = black76(F, K, iv * iv * T, call)
        return usd / F if inverse else usd
    return {"instrument_name": name, "underlying_price": F, "bid_price": px(bid_iv),
            "ask_price": px(ask_iv), "mark_iv": 100 * (bid_iv + ask_iv) / 2,
            "estimated_delivery_price": 45969.43, "underlying_index": "BTC-11DEC26"}


def test_deribit_inverse_prices_are_inverted_to_implied_vols():
    rows = [_deribit_row("BTC-11DEC26-46000-P", 46010.0, 46000.0, False, 0.70, 0.74),
            _deribit_row("BTC-11DEC26-50000-C", 46010.0, 50000.0, True, 0.75, 0.80)]
    got = {q.strike: q for q in parse_deribit(rows, NOW)}
    put, call = got[46000.0], got[50000.0]
    assert put.expiry_ts == EXP and not put.call and call.call
    assert put.bid_iv == pytest.approx(0.70, abs=1e-6) and put.ask_iv == pytest.approx(0.74, abs=1e-6)
    assert call.mark_iv == pytest.approx(0.775)
    assert (put.forward, put.index, put.venue, put.coin) == (46010.0, 45969.43, "deribit", "BTC")


def test_deribit_linear_strikes_use_d_for_the_decimal_point():
    row = _deribit_row("SOL_USDC-11DEC26-60d5-C", 60.9, 60.5, True, 0.80, 0.90, inverse=False)
    (q,) = parse_deribit([row], NOW, coins=("SOL",))
    assert (q.coin, q.strike) == ("SOL", 60.5)
    assert q.bid_iv == pytest.approx(0.80, abs=1e-6)


def test_deribit_skips_other_coins_expired_and_one_sided_quotes():
    one_sided = _deribit_row("BTC-11DEC26-60000-C", 46010.0, 60000.0, True, 0.9, 1.0)
    one_sided["bid_price"] = 0.0
    expired = _deribit_row("BTC-11DEC26-46000-C", 46010.0, 46000.0, True, 0.7, 0.8)
    got = parse_deribit([one_sided, _deribit_row("ETH-11DEC26-1400-C", 1420.0, 1400.0, True, 0.6, 0.7)],
                        NOW, coins=("BTC",))
    assert [(q.strike, q.bid_iv) for q in got] == [(60000.0, None)]
    assert parse_deribit([expired], EXP + 1) == []


def test_bybit_placeholders_are_not_volatilities():
    rows = [
        {"symbol": "BTC-11DEC26-55000-P-USDT", "bid1Price": "9015", "bid1Iv": "0.8089",
         "ask1Price": "9185", "ask1Iv": "1.3767", "markIv": "1.1238",
         "underlyingPrice": "45991.01", "indexPrice": "46002.60"},
        {"symbol": "BTC-11DEC26-60000-C-USDT", "bid1Price": "0", "bid1Iv": "0",
         "ask1Price": "5", "ask1Iv": "1.1", "markIv": "1.0", "underlyingPrice": "45991.01",
         "indexPrice": "46002.60"},
        {"symbol": "ETH-11DEC26-1400-C-USDT", "bid1Price": "1", "bid1Iv": "0.6"},
    ]
    got = parse_bybit(rows, "BTC")
    assert len(got) == 2
    a, b = got
    assert (a.strike, a.call, a.bid_iv, a.ask_iv, a.forward, a.index) == (
        55000.0, False, 0.8089, 1.3767, 45991.01, 46002.60)
    assert b.bid_iv is None and b.ask_iv == 1.1
    assert a.expiry_ts == EXP


def test_okx_keeps_the_tighter_of_the_two_margin_families():
    rows = [
        {"instId": "BTC-USD-261211-46000-C", "bidVol": "0.60", "askVol": "0.70", "markVol": "0.65", "fwdPx": "45910.38"},
        {"instId": "BTC-USD_UM-261211-46000-C", "bidVol": "0.63", "askVol": "0.66", "markVol": "0.645", "fwdPx": "45911"},
        {"instId": "BTC-USD-261211-40000-P", "bidVol": "", "askVol": "0.9", "markVol": "0.8", "fwdPx": "45910.38"},
    ]
    got = {(q.strike, q.call): q for q in parse_okx(rows, "BTC", index=46037.9)}
    assert len(got) == 2
    q = got[(46000.0, True)]
    assert (q.bid_iv, q.ask_iv, q.forward, q.index, q.expiry_ts) == (0.63, 0.66, 45911.0, 46037.9, EXP)
    assert got[(40000.0, False)].bid_iv is None


def test_binance_uses_its_index_as_the_forward_and_drops_placeholders():
    rows = [{"symbol": "SOL-261211-60-C", "bidIV": "0.00000060", "askIV": "-1.0", "markIV": "0.575"},
            {"symbol": "SOL-261211-55-P", "bidIV": "0.52", "askIV": "0.58", "markIV": "0.55"},
            {"symbol": "BTC-261211-46000-C", "bidIV": "0.5", "askIV": "0.6", "markIV": "0.55"}]
    got = parse_binance(rows, "SOL", index=60.908)
    assert len(got) == 2
    assert got[0].bid_iv is None and got[0].ask_iv is None and got[0].mark_iv == 0.575
    assert (got[1].bid_iv, got[1].forward, got[1].index) == (0.52, 60.908, 60.908)


def test_venue_ratios_put_forwards_in_binance_usdt_terms():
    quotes = parse_okx([{"instId": "BTC-USD-261211-46000-C", "bidVol": "0.6", "askVol": "0.7",
                         "fwdPx": "45910"}], "BTC", index=46000.0)
    assert venue_ratios(quotes, 46046.0) == {"okx": pytest.approx(1.001)}


def test_realized_vol_annualises_hourly_closes():
    closes = [100.0]
    for i in range(168):
        closes.append(closes[-1] * math.exp(0.01 if i % 2 == 0 else -0.01))
    rv = realized_vol(closes, 24 * 365)
    assert rv == pytest.approx(0.01 * math.sqrt(24 * 365) * math.sqrt(168 / 167), rel=1e-3)
    assert realized_vol([100.0], 24 * 365) is None
