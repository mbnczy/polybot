"""
core/options_feed.py
────────────────────
Implied volatilities from four crypto options venues, normalised into one quote
type, plus the spot the Polymarket markets settle on (Binance <COIN>USDT).

Coverage measured on 2026-12-06 (expiries within 35 days, two-sided quotes):
  BTC, ETH  Deribit is the primary: daily expiries, 40-150 strikes each, nearly
            all two-sided. OKX, Bybit and Binance give the cross-venue check.
  SOL       OKX and Binance (Bybit when it quotes). Deribit lists SOL_USDC
            options but 0-5 of ~90 strikes an expiry had both a bid and an ask.
  XRP       Bybit and Binance. Deribit's XRP_USDC books were empty; OKX lists none.
All of them expire at 08:00 UTC, every venue's API is public, and none needs a key
at one request a minute.

Every venue reports implied volatility except Deribit's book summary, which gives
prices: in the coin for the inverse BTC/ETH options (USD = coin price x the
expiry's underlying), in USDC for the linear ones. Those are inverted here.

The parsers are pure (tested on recorded payloads); OptionsFeed only fetches.
"""

from __future__ import annotations

import asyncio
import logging
import math
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Iterable

import aiohttp
import numpy as np

from strategy.options_pricer import YEAR_S, implied_total_variance_many

logger = logging.getLogger(__name__)

VENUES: dict[str, tuple[str, ...]] = {
    "BTC": ("deribit", "okx", "bybit", "binance"),
    "ETH": ("deribit", "okx", "bybit", "binance"),
    "SOL": ("okx", "binance", "bybit"),
    "XRP": ("bybit", "binance"),
}
# Venues whose quotes enter the smile fit; the rest are only the cross-check.
FIT_VENUES: dict[str, tuple[str, ...]] = {
    "BTC": ("deribit",),
    "ETH": ("deribit",),
    "SOL": ("okx", "binance", "bybit"),
    "XRP": ("bybit", "binance"),
}
SPOT_SYMBOL: dict[str, str] = {"BTC": "BTCUSDT", "ETH": "ETHUSDT", "SOL": "SOLUSDT", "XRP": "XRPUSDT"}

_DERIBIT = "https://www.deribit.com/api/v2/public"
_BYBIT = "https://api.bybit.com/v5/market/tickers"
_OKX = "https://www.okx.com/api/v5"
_BINANCE_EAPI = "https://eapi.binance.com/eapi/v1"
_BINANCE_SPOT = "https://api.binance.com/api/v3"


@dataclass(frozen=True)
class OptionQuote:
    venue:     str
    coin:      str
    expiry_ts: float
    strike:    float
    call:      bool
    bid_iv:    "float | None"     # annualised, as a fraction
    ask_iv:    "float | None"
    mark_iv:   "float | None"
    forward:   "float | None"     # the venue's underlying for this expiry
    index:     "float | None"     # the venue's spot index, for the basis to Binance


def _expiry_ts(year: int, month: int, day: int) -> float:
    return datetime(year, month, day, 8, 0, tzinfo=timezone.utc).timestamp()


def _ddmmmyy(s: str) -> "float | None":
    try:
        d = datetime.strptime(s.upper(), "%d%b%y")
    except ValueError:
        return None
    return _expiry_ts(d.year, d.month, d.day)


def _yymmdd(s: str) -> "float | None":
    if len(s) != 6 or not s.isdigit():
        return None
    try:
        return _expiry_ts(2000 + int(s[:2]), int(s[2:4]), int(s[4:]))
    except ValueError:
        return None


def _iv(x) -> "float | None":
    """An implied volatility as a fraction, or None for the venues' 0 / -1 / 6e-7 placeholders."""
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if 0.01 < v < 10.0 and math.isfinite(v) else None


def _pos(x) -> "float | None":
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if v > 0 and math.isfinite(v) else None


# ═══════════════════════════════════════════════════════════════════════════════
# Parsers (pure)
# ═══════════════════════════════════════════════════════════════════════════════

def parse_deribit(rows: Iterable[dict], now_ts: float, coins: Iterable[str] = ("BTC", "ETH")
                  ) -> list[OptionQuote]:
    """
    get_book_summary_by_currency rows -> quotes, bid/ask IV by inverting prices.
    BTC-7DEC26-46000-C is inverse (price in BTC); SOL_USDC-7DEC26-60d5-C linear.
    """
    want = set(coins)
    meta, prices, Fs, Ks, calls = [], [], [], [], []
    for r in rows:
        parts = str(r.get("instrument_name") or "").split("-")
        if len(parts) != 4 or parts[3] not in ("C", "P"):
            continue
        base = parts[0]
        coin = base.split("_")[0]
        if coin not in want:
            continue
        exp = _ddmmmyy(parts[1])
        try:
            strike = float(parts[2].replace("d", "."))
        except ValueError:
            continue
        F = _pos(r.get("underlying_price"))
        if exp is None or F is None or exp <= now_ts:
            continue
        mult = 1.0 if "_" in base else F
        call = parts[3] == "C"
        bid, ask = _pos(r.get("bid_price")), _pos(r.get("ask_price"))
        mark = r.get("mark_iv")
        meta.append((coin, exp, strike, call, F, _pos(r.get("estimated_delivery_price")),
                     None if mark is None else _iv(float(mark) / 100.0)))
        for p in (bid, ask):
            prices.append(np.nan if p is None else p * mult)
            Fs.append(F)
            Ks.append(strike)
            calls.append(call)
    if not meta:
        return []
    w = implied_total_variance_many(prices, Fs, Ks, calls)
    out = []
    for i, (coin, exp, strike, call, F, idx, mark) in enumerate(meta):
        T = (exp - now_ts) / YEAR_S
        wb, wa = w[2 * i], w[2 * i + 1]
        bid_iv = math.sqrt(wb / T) if math.isfinite(wb) and wb > 0 else None
        ask_iv = math.sqrt(wa / T) if math.isfinite(wa) and wa > 0 else None
        out.append(OptionQuote("deribit", coin, exp, strike, call, _iv(bid_iv), _iv(ask_iv),
                               mark, F, idx))
    return out


def parse_bybit(rows: Iterable[dict], coin: str) -> list[OptionQuote]:
    """/v5/market/tickers?category=option rows: BTC-9DEC26-55000-P-USDT."""
    out = []
    for r in rows:
        parts = str(r.get("symbol") or "").split("-")
        if len(parts) < 4 or parts[0] != coin or parts[3] not in ("C", "P"):
            continue
        exp = _ddmmmyy(parts[1])
        try:
            strike = float(parts[2])
        except ValueError:
            continue
        if exp is None:
            continue
        bid_iv = _iv(r.get("bid1Iv")) if _pos(r.get("bid1Price")) else None
        ask_iv = _iv(r.get("ask1Iv")) if _pos(r.get("ask1Price")) else None
        out.append(OptionQuote("bybit", coin, exp, strike, parts[3] == "C", bid_iv, ask_iv,
                               _iv(r.get("markIv")), _pos(r.get("underlyingPrice")),
                               _pos(r.get("indexPrice"))))
    return out


def parse_okx(rows: Iterable[dict], coin: str, index: "float | None" = None) -> list[OptionQuote]:
    """
    /public/opt-summary rows: BTC-USD-261207-46000-C and BTC-USD_UM-... are the
    coin- and USD-margined families of the same strikes; one quote is kept per
    strike, the tighter.
    """
    best: dict[tuple, OptionQuote] = {}
    for r in rows:
        parts = str(r.get("instId") or "").split("-")
        if len(parts) < 5 or parts[0] != coin or parts[-1] not in ("C", "P"):
            continue
        exp = _yymmdd(parts[-3])
        try:
            strike = float(parts[-2])
        except ValueError:
            continue
        if exp is None:
            continue
        q = OptionQuote("okx", coin, exp, strike, parts[-1] == "C", _iv(r.get("bidVol")),
                        _iv(r.get("askVol")), _iv(r.get("markVol")), _pos(r.get("fwdPx")), index)
        key = (exp, strike, q.call)
        old = best.get(key)
        if old is None or _spread(q) < _spread(old):
            best[key] = q
    return list(best.values())


def parse_binance(rows: Iterable[dict], coin: str, index: "float | None" = None) -> list[OptionQuote]:
    """
    /eapi/v1/mark rows: BTC-261207-46000-C. Binance publishes no forward; for
    expiries of days the index stands in (the basis is a few basis points).
    """
    out = []
    for r in rows:
        parts = str(r.get("symbol") or "").split("-")
        if len(parts) != 4 or parts[0] != coin or parts[3] not in ("C", "P"):
            continue
        exp = _yymmdd(parts[1])
        try:
            strike = float(parts[2])
        except ValueError:
            continue
        if exp is None:
            continue
        out.append(OptionQuote("binance", coin, exp, strike, parts[3] == "C", _iv(r.get("bidIV")),
                               _iv(r.get("askIV")), _iv(r.get("markIV")), index, index))
    return out


def _spread(q: OptionQuote) -> float:
    if q.bid_iv is None or q.ask_iv is None:
        return math.inf
    return q.ask_iv - q.bid_iv


def venue_ratios(quotes: Iterable[OptionQuote], spot: float) -> dict[str, float]:
    """Binance <COIN>USDT spot over each venue's own index: the factor that puts a
    venue's forward in the market's settlement currency."""
    idx: dict[str, list[float]] = {}
    for q in quotes:
        if q.index:
            idx.setdefault(q.venue, []).append(q.index)
    return {v: spot / float(np.median(xs)) for v, xs in idx.items() if xs}


def realized_vol(closes: list[float], periods_per_year: float) -> "float | None":
    """Annualised close-to-close volatility of a candle series."""
    xs = [c for c in closes if c and c > 0]
    if len(xs) < 3:
        return None
    r = np.diff(np.log(np.asarray(xs, dtype=float)))
    return float(np.std(r, ddof=1) * math.sqrt(periods_per_year))


# ═══════════════════════════════════════════════════════════════════════════════
# Fetching
# ═══════════════════════════════════════════════════════════════════════════════

class OptionsFeed:
    """
    One HTTP session over all venues. Each call returns what it could get and
    names what failed: a venue that is down costs its cross-check, not the cycle.
    """

    def __init__(self, session: aiohttp.ClientSession, timeout_s: float = 20.0):
        self._session = session
        self._timeout = aiohttp.ClientTimeout(total=timeout_s)

    async def _get(self, url: str, params: "dict | None" = None):
        async with self._session.get(url, params=params, timeout=self._timeout,
                                     headers={"Accept-Encoding": "gzip"}) as r:
            if r.status != 200:
                raise RuntimeError(f"HTTP {r.status} from {url.split('/')[2]}")
            return await r.json(content_type=None)

    async def chain(self, coin: str, now_ts: float) -> "tuple[list[OptionQuote], dict[str, str]]":
        """Every configured venue's quotes for `coin`, and {venue: error} for the ones that failed."""
        venues = VENUES.get(coin, ())
        jobs = {v: asyncio.create_task(self._venue(v, coin, now_ts)) for v in venues}
        quotes: list[OptionQuote] = []
        errors: dict[str, str] = {}
        for v, task in jobs.items():
            try:
                quotes.extend(await task)
            except Exception as exc:  # noqa: BLE001 — one venue down is not a failed cycle
                errors[v] = f"{type(exc).__name__}: {exc}"[:200]
        return quotes, errors

    async def _venue(self, venue: str, coin: str, now_ts: float) -> list[OptionQuote]:
        if venue == "deribit":
            cur = coin if coin in ("BTC", "ETH") else "USDC"
            j = await self._get(f"{_DERIBIT}/get_book_summary_by_currency",
                                {"currency": cur, "kind": "option"})
            return parse_deribit(j.get("result") or [], now_ts, coins=(coin,))
        if venue == "bybit":
            j = await self._get(_BYBIT, {"category": "option", "baseCoin": coin})
            if str(j.get("retCode")) != "0":
                raise RuntimeError(f"bybit retCode {j.get('retCode')}: {j.get('retMsg')}")
            return parse_bybit((j.get("result") or {}).get("list") or [], coin)
        if venue == "okx":
            summary, idx = await asyncio.gather(
                self._get(f"{_OKX}/public/opt-summary", {"uly": f"{coin}-USD"}),
                self._get(f"{_OKX}/market/index-tickers", {"instId": f"{coin}-USD"}),
            )
            index = None
            for row in idx.get("data") or []:
                index = _pos(row.get("idxPx"))
            return parse_okx(summary.get("data") or [], coin, index)
        if venue == "binance":
            marks, idx = await asyncio.gather(
                self._get(f"{_BINANCE_EAPI}/mark"),
                self._get(f"{_BINANCE_EAPI}/index", {"underlying": SPOT_SYMBOL[coin]}),
            )
            return parse_binance(marks or [], coin, _pos((idx or {}).get("indexPrice")))
        raise ValueError(f"unknown venue {venue}")

    async def spot(self, coins: Iterable[str]) -> dict[str, float]:
        """Binance <COIN>USDT mid, the price the markets settle on."""
        syms = [SPOT_SYMBOL[c] for c in coins if c in SPOT_SYMBOL]
        j = await self._get(f"{_BINANCE_SPOT}/ticker/bookTicker",
                            {"symbols": "[" + ",".join(f'"{s}"' for s in syms) + "]"})
        back = {v: k for k, v in SPOT_SYMBOL.items()}
        out = {}
        for row in j or []:
            bid, ask = _pos(row.get("bidPrice")), _pos(row.get("askPrice"))
            coin = back.get(row.get("symbol"))
            if coin and bid and ask:
                out[coin] = 0.5 * (bid + ask)
        return out

    async def realized_vol(self, coin: str, days: int = 7) -> "float | None":
        """RV over `days` from Binance 1-hour closes, for the VRP proxy IV_ATM - RV."""
        j = await self._get(f"{_BINANCE_SPOT}/klines",
                            {"symbol": SPOT_SYMBOL[coin], "interval": "1h", "limit": 24 * days + 1})
        closes = [float(row[4]) for row in j or [] if len(row) > 4]
        return realized_vol(closes, 24.0 * 365.0)


def now() -> float:
    return time.time()
