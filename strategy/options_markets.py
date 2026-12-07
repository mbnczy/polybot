"""
strategy/options_markets.py
───────────────────────────
Which Polymarket markets the options fair value can price, and exactly when and on
what each settles.

In scope (spec P1), the daily crypto price markets of BTC, ETH, SOL and XRP:
  "Will the price of Bitcoin be above $48,000 on December 7?"               above
  "Will the price of Bitcoin be between $52,000 and $54,000 on December 8?" bracket
  "Will the price of Bitcoin be less than $52,000 on December 8?"           bracket, open below
  "Will the price of Bitcoin be greater than $70,000 on December 8?"        bracket, open above
On 2026-12-06 there were 616 of them, one "above" and one bracket event per coin
and day for the next six days, 11 strikes each, all settling on Binance's
<COIN>/USDT 1-minute candle closing at 12:00 ET.

A market is taken only if its rules say exactly that: the pair, the candle, the
clock time and the time zone, and an end date that agrees with them. Anything
else is refused with a reason: a 4-8 hour or index mismatch against the options'
08:00 UTC settlement shows up as a false 2-4 c edge (spec 5.1).

Out of scope: "hit"/"reach" (path-dependent), "Up or Down", the hourly ladders
("on December 6, 9AM ET?"); their questions do not match the patterns below.
Nothing here does I/O.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

_ET = ZoneInfo("America/New_York")

COINS: dict[str, str] = {"Bitcoin": "BTC", "Ethereum": "ETH", "Solana": "SOL", "XRP": "XRP"}

# Gamma series of the in-scope events: (above ladder, bracket set) per coin.
SERIES: dict[str, tuple[str, str]] = {
    "BTC": ("btc-multi-strikes-weekly", "bitcoin-neg-risk-weekly"),
    "ETH": ("ethereum-multi-strikes-weekly", "ethereum-neg-risk-weekly"),
    "SOL": ("solana-multi-strikes-weekly", "solana-neg-risk-weekly"),
    "XRP": ("xrp-multi-strikes-weekly", "xrp-neg-risk-weekly"),
}

_NAME = r"(?P<name>Bitcoin|Ethereum|Solana|XRP)"
_NUM = r"\$(?P<{}>\d[\d,]*(?:\.\d+)?)"
_DATE = r"on (?P<month>[A-Z][a-z]+) (?P<day>\d{1,2})\?$"
_Q_ABOVE = re.compile(rf"^Will the price of {_NAME} be above {_NUM.format('lo')} {_DATE}")
_Q_BETWEEN = re.compile(rf"^Will the price of {_NAME} be between {_NUM.format('lo')} and "
                        rf"{_NUM.format('hi')} {_DATE}")
_Q_LESS = re.compile(rf"^Will the price of {_NAME} be less than {_NUM.format('hi')} {_DATE}")
_Q_GREATER = re.compile(rf"^Will the price of {_NAME} be greater than {_NUM.format('lo')} {_DATE}")

_RULE_CANDLE = re.compile(r"Binance 1 minute candle for (?P<pair>[A-Z]+/USDT) closing at "
                          r"(?P<hh>\d{1,2}):(?P<mm>\d{2}) in the ET timezone")
_RULE_ABOVE = "higher than the price specified in the title"
_RULE_EDGE = "falls exactly between two brackets, then this market will resolve to the higher range bracket"

_MONTHS = {m: i for i, m in enumerate(
    ["January", "February", "March", "April", "May", "June", "July", "August",
     "September", "October", "November", "December"], start=1)}


@dataclass(frozen=True)
class PriceMarket:
    """
    One market as a digital on <coin>/USDT at expiry_ts. It pays on
    lo <= S < hi, with lo None for "below hi" and hi None for "at or above lo";
    an "above" market is lo = strike, hi = None, strictly above (no mass at a
    point, so the same number).
    """
    condition_id: str
    question:     str
    coin:         str
    kind:         str               # "above" or "bracket"
    lo:           "float | None"
    hi:           "float | None"
    expiry_ts:    float             # epoch seconds, from the rules' clock time
    yes_token:    str
    no_token:     str
    tick:         float
    min_size:     float
    fee_rate:     float
    neg_risk:     bool
    event_slug:   str

    def fair(self, surface) -> "float | None":
        """P_Q of YES on an options surface (strategy.options_pricer.Surface)."""
        if self.kind == "above":
            return surface.prob_above(self.lo, self.expiry_ts)
        return surface.prob_between(self.lo, self.hi, self.expiry_ts)

    def days_left(self, now_ts: float) -> float:
        return (self.expiry_ts - now_ts) / 86400.0


def _num(s: str) -> float:
    return float(s.replace(",", ""))


def _json_list(v) -> list:
    if isinstance(v, list):
        return v
    try:
        got = json.loads(v or "[]")
    except (TypeError, ValueError):
        return []
    return got if isinstance(got, list) else []


def _fee_rate(market: dict) -> "float | None":
    if market.get("feesEnabled") is False:
        return 0.0
    sched = market.get("feeSchedule")
    if isinstance(sched, dict):
        try:
            rate = float(sched.get("rate"))
        except (TypeError, ValueError):
            return None
        return rate if 0.0 <= rate <= 1.0 else None
    return None


def _end_ts(market: dict, event: "dict | None") -> "float | None":
    raw = market.get("endDate") or (event or {}).get("endDate")
    if not raw:
        return None
    try:
        return datetime.fromisoformat(str(raw).replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def settlement_ts(month: str, day: int, hh: int, mm: int, near_ts: float) -> "float | None":
    """
    The rules' clock time in New York on the title's date, as epoch seconds.
    The title carries no year: the one that lands nearest `near_ts` (the end
    date) is taken, which handles December markets ending in January.
    """
    mon = _MONTHS.get(month)
    if mon is None:
        return None
    base = datetime.fromtimestamp(near_ts, timezone.utc).year
    best = None
    for year in (base - 1, base, base + 1):
        try:
            ts = datetime(year, mon, day, hh, mm, tzinfo=_ET).timestamp()
        except ValueError:
            continue
        if best is None or abs(ts - near_ts) < abs(best - near_ts):
            best = ts
    return best


def parse_market(market: dict, event: "dict | None" = None,
                 max_end_gap_s: float = 120.0) -> "tuple[PriceMarket | None, str]":
    """(the market, "") if it is in scope and its rules are unambiguous, else (None, why)."""
    q = str(market.get("question") or "").strip()
    kind, m = "above", _Q_ABOVE.match(q)
    if m is None:
        for k, rx in (("bracket", _Q_BETWEEN), ("bracket", _Q_LESS), ("bracket", _Q_GREATER)):
            m = rx.match(q)
            if m:
                kind = k
                break
    if m is None:
        return None, "not a daily crypto price question"
    coin = COINS[m.group("name")]
    gd = m.groupdict()
    lo = _num(gd["lo"]) if gd.get("lo") else None
    hi = _num(gd["hi"]) if gd.get("hi") else None
    if lo is not None and hi is not None and not lo < hi:
        return None, "bracket bounds out of order"

    desc = str(market.get("description") or "")
    rule = _RULE_CANDLE.search(desc)
    if rule is None:
        return None, "rules do not name a Binance 1-minute candle in ET"
    if rule.group("pair") != f"{coin}/USDT":
        return None, f"rules settle on {rule.group('pair')}, not {coin}/USDT"
    if kind == "above" and _RULE_ABOVE not in desc:
        return None, "rules do not say 'higher than' the title price"
    if kind == "bracket" and _RULE_EDGE not in desc:
        return None, "rules do not say which bracket owns an exact boundary"
    src = str(market.get("resolutionSource") or (event or {}).get("resolutionSource") or "")
    if src and "binance.com" not in src:
        return None, f"resolution source is {src}"

    end = _end_ts(market, event)
    if end is None:
        return None, "no end date"
    expiry = settlement_ts(m.group("month"), int(m.group("day")),
                           int(rule.group("hh")), int(rule.group("mm")), end)
    if expiry is None:
        return None, "unreadable date"
    if abs(expiry - end) > max_end_gap_s:
        return None, (f"end date {datetime.fromtimestamp(end, timezone.utc):%Y-%m-%d %H:%M} UTC "
                      f"disagrees with the rules' {rule.group('hh')}:{rule.group('mm')} ET")

    outcomes = [str(x).strip().lower() for x in _json_list(market.get("outcomes"))]
    tokens = [str(x) for x in _json_list(market.get("clobTokenIds"))]
    if outcomes[:2] != ["yes", "no"] or len(tokens) < 2:
        return None, "outcomes are not Yes/No with two tokens"
    rate = _fee_rate(market)
    if rate is None:
        return None, "no fee schedule"
    try:
        tick = float(market.get("orderPriceMinTickSize") or 0.01)
        min_size = float(market.get("orderMinSize") or 5.0)
    except (TypeError, ValueError):
        return None, "unreadable tick or minimum size"
    return PriceMarket(
        condition_id=str(market.get("conditionId") or ""),
        question=q, coin=coin, kind=kind, lo=lo, hi=hi, expiry_ts=expiry,
        yes_token=tokens[0], no_token=tokens[1], tick=tick, min_size=min_size,
        fee_rate=rate, neg_risk=bool(market.get("negRisk")),
        event_slug=str((event or {}).get("slug") or ""),
    ), ""


def tradeable(market: dict) -> bool:
    """Open for orders right now, as Gamma reports it."""
    return (bool(market.get("active", True)) and not market.get("closed")
            and market.get("acceptingOrders", True) is not False
            and market.get("enableOrderBook", True) is not False)


def select(events: list[dict], now_ts: float, min_days: float = 0.0, max_days: float = 30.0
           ) -> "tuple[list[PriceMarket], dict[str, int]]":
    """
    Every in-scope, open market of the events with min_days <= time left <=
    max_days, plus a count of refusals by reason (so a rules change on
    Polymarket's side shows up as a jump in one reason, not as silence).
    """
    out: list[PriceMarket] = []
    refused: dict[str, int] = {}
    for ev in events:
        for mk in ev.get("markets") or []:
            if not tradeable(mk):
                continue
            pm, why = parse_market(mk, ev)
            if pm is None:
                key = "end date disagrees with the rules" if "disagrees" in why else why
                refused[key] = refused.get(key, 0) + 1
                continue
            d = pm.days_left(now_ts)
            if min_days <= d <= max_days:
                out.append(pm)
    return out, refused
