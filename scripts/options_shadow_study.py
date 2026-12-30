#!/usr/bin/env python3
"""
scripts/options_shadow_study.py
───────────────────────────────
Phase 1 of the options fair-value module: watch, price and record. It never
trades, holds no key and places no order.

  run       Every minute: option chains from Deribit/OKX/Bybit/Binance -> one SVI
            surface per coin -> P_Q for every in-scope Polymarket market (daily
            "above" and bracket markets; BTC and ETH by default, see
            DEFAULT_COINS), next to its book. Written as gzip JSONL under
            --data-dir; writing pauses below --min-free-mb of disk.
  snapshot  One cycle, printed: each smile's fit, the venues' ATM vols, and the
            markets furthest from fair with the entries the E1 rules would take.
  report    Once markets have resolved: Brier score of P_Q against the Polymarket
            mid by horizon; the gap by book width and by P_Q; how fast the gap
            closes in tradeable books and which price closes it; a Q->P
            calibration fit; how often E1 could enter at all; and the E1 rules
            replayed on the record in variants (taker at the recorded ask with
            fees; maker filled only by a later trade through its price, from the
            Data API) - the evidence for the spec's go/no-go gate. E2 (fixed
            2026-12-10, see E2_FIXED) is tested by the record after it: --since.

    python scripts/options_shadow_study.py run       # data/options_shadow (git-ignored)
    python scripts/options_shadow_study.py snapshot
    python scripts/options_shadow_study.py report [--since 2026-12-10T20:00]
"""

from __future__ import annotations

import argparse
import asyncio
import bisect
import gzip
import hashlib
import json
import logging
import math
import shutil
import signal
import statistics
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import aiohttp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.options_feed import FIT_VENUES, OptionsFeed, venue_ratios  # noqa: E402
from strategy import options_signals as sig  # noqa: E402
from strategy.options_markets import SERIES, PriceMarket, select  # noqa: E402
from strategy.options_pricer import (  # noqa: E402
    Surface, SliceReport, brier, build_surface, fit_calibration, logit,
)

log = logging.getLogger("options_shadow")

GAMMA = "https://gamma-api.polymarket.com"
CLOB = "https://clob.polymarket.com"
DATA_API = "https://data-api.polymarket.com"
# SOL and XRP are parsed and priceable, but their option books were 15-40 vol
# points wide near the money on Bybit and 100+ on OKX (2026-12-06; BTC: 1-5), too
# loose for a fair value to trade a 4-5 c edge against. The spec activates them in
# Phase 3; until then the watch covers BTC and ETH (--coins to change).
DEFAULT_COINS = ("BTC", "ETH")
# The spec's cross-venue guard: an expiry on which the venues' ATM vols differ by
# more than this is not traded on (a stuck or broken feed, not an edge).
ANOMALY_VOL = 0.03
HORIZONS_H = (48, 24, 12, 6, 2)
# "Tails" for the report's variant: P_Q or 1 - P_Q under this.
TAIL = 0.15
# E2, fixed after four days of record in which E1 lost on entries 10-12 h before
# expiry that one BTC rally (2026-12-09) hit together: E1 with entries, resting
# bids included, only from a day before expiry, and one position or bid per coin
# and expiry. Only the record after E2_FIXED tests it (report --since).
E2_FIXED = "2026-12-10T20:00"
E2_MIN_DAYS = 1.0
E2_MAX_PER_EXPIRY = 1
# What the live guard (execution/options_guard.py) reads, in --data-dir: rewritten
# whole each cycle, so it never grows.
FEED_NAME = "feed.json"


# ═══════════════════════════════════════════════════════════════════════════════
# Pure helpers (tested)
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class Top:
    """A token's best levels and the USDC resting within two cents of each."""
    bid: "float | None"
    ask: "float | None"
    bid_size: float
    ask_size: float
    bid_depth: float
    ask_depth: float


def top_of_book(book: dict) -> Top:
    bids = [(float(x["price"]), float(x["size"])) for x in book.get("bids") or []]
    asks = [(float(x["price"]), float(x["size"])) for x in book.get("asks") or []]
    bid = max((p for p, _ in bids), default=None)
    ask = min((p for p, _ in asks), default=None)
    bsz = sum(s for p, s in bids if bid is not None and p == bid)
    asz = sum(s for p, s in asks if ask is not None and p == ask)
    bdep = sum(p * s for p, s in bids if bid is not None and p >= bid - 0.02 - 1e-9)
    adep = sum(p * s for p, s in asks if ask is not None and p <= ask + 0.02 + 1e-9)
    return Top(bid, ask, bsz, asz, round(bdep, 2), round(adep, 2))


def anomalies(coin: str, reports: Iterable[SliceReport], limit: float = ANOMALY_VOL) -> dict[float, bool]:
    """
    expiry -> True when the venues disagree: the fitted ATM vol against the median
    of the cross-check venues (or, where every venue is in the fit, the venues
    against each other) differs by more than `limit`.
    """
    fit = set(FIT_VENUES.get(coin, ()))
    out = {}
    for r in reports:
        if not r.ok or r.atm_iv is None:
            continue
        others = [v for k, v in r.venues.items() if v is not None and k not in fit]
        if others:
            out[r.expiry_ts] = abs(r.atm_iv - statistics.median(others)) > limit
        else:
            own = [v for v in r.venues.values() if v is not None]
            out[r.expiry_ts] = len(own) >= 2 and (max(own) - min(own)) > limit
    return out


def market_flags(pm: PriceMarket, surface: Surface, anomalous: dict[float, bool]) -> str:
    """'a' when a slice around the market's expiry is anomalous; 'x' when there is none."""
    exps = [s.expiry_ts for s in surface.slices]
    before = [e for e in exps if e <= pm.expiry_ts]
    after = [e for e in exps if e >= pm.expiry_ts]
    if not after:
        return "x"
    near = ([before[-1]] if before else []) + [after[0]]
    return "a" if any(anomalous.get(e, False) for e in near) else ""


def is_dead(pq: float, top: Top) -> bool:
    """A strike nobody can trade either way: priced and quoted at the floor or the ceiling."""
    lo = pq < 0.003 and (top.ask is None or top.ask <= 0.003)
    hi = pq > 0.997 and (top.bid is None or top.bid >= 0.997)
    return lo or hi


def short_id(condition_id: str) -> str:
    """
    A 16-hex key for a market in the record. A hash of the whole id, not a prefix:
    Gamma's newer condition ids are structured (2026-12-06: every bracket of an
    event shares the first 60 hex digits and differs near the end), so a prefix
    would fold a ladder's markets into one.
    """
    return hashlib.blake2b(condition_id.encode(), digest_size=8).hexdigest()


def snapshot_row(now: float, pm: PriceMarket, pq: float, top: Top, forward: "float | None",
                 atm: "float | None", flags: str) -> dict:
    return {"t": int(now), "id": short_id(pm.condition_id), "pq": round(pq, 5),
            "bb": top.bid, "ba": top.ask, "bs": round(top.bid_size, 2), "as": round(top.ask_size, 2),
            "bd": top.bid_depth, "ad": top.ask_depth,
            "F": None if forward is None else float(f"{forward:.6g}"),
            "iv": None if atm is None else round(atm, 4), "fl": flags}


def market_meta(pm: PriceMarket) -> dict:
    return {"id": short_id(pm.condition_id), "cid": pm.condition_id, "q": pm.question, "coin": pm.coin,
            "kind": pm.kind, "lo": pm.lo, "hi": pm.hi, "exp": pm.expiry_ts, "yes": pm.yes_token,
            "no": pm.no_token, "tick": pm.tick, "min": pm.min_size, "fee": pm.fee_rate,
            "slug": pm.event_slug}


def feed_payload(now: float, surfaces: "dict[str, Surface]", anomalous: "dict[str, dict[float, bool]]",
                 markets: Iterable[PriceMarket]) -> dict:
    """
    What the live guard reads: each coin's smiles with the spot and time they were
    fitted at, the expiries the cross-venue guard flagged, and the markets in
    scope. The guard re-prices the smiles at its own fresher spot
    (Surface.rescaled); the fitting, 20-30 s of CPU a cycle, stays in this process.
    """
    return {
        "t": round(now, 3),
        "coins": {coin: {"spot": s.spot, "built": s.built_ts,
                         "slices": [[sl.expiry_ts, sl.forward, *sl.svi.as_tuple()] for sl in s.slices],
                         "anom": sorted(e for e, bad in anomalous.get(coin, {}).items() if bad)}
                  for coin, s in surfaces.items()},
        "markets": [{**market_meta(pm), "neg": pm.neg_risk} for pm in markets if pm.expiry_ts > now],
    }


def write_feed(path: Path, payload: dict) -> None:
    """Atomically: the guard must never read half a file."""
    try:
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, separators=(",", ":")))
        tmp.replace(path)
    except OSError as exc:
        log.warning("feed %s not written: %s", path, exc)


# ═══════════════════════════════════════════════════════════════════════════════
# Recording
# ═══════════════════════════════════════════════════════════════════════════════

class Recorder:
    """
    Buffered gzip JSONL: one file per stream and UTC day, one gzip member per flush
    (a concatenation of members is a valid gzip file). Stops writing, loudly,
    below `min_free_mb`: the VM's disk was at 95% when this was written.
    """

    def __init__(self, root: Path, min_free_mb: float):
        self.root = root
        root.mkdir(parents=True, exist_ok=True)
        self.min_free_mb = min_free_mb
        self.buf: dict[str, list[str]] = defaultdict(list)
        self.paused = False

    def add(self, stream: str, row: dict) -> None:
        day = time.strftime("%Y%m%d", time.gmtime(row.get("t", time.time())))
        self.buf[f"{stream}-{day}.jsonl.gz"].append(json.dumps(row, separators=(",", ":")))

    def flush(self) -> None:
        free_mb = shutil.disk_usage(self.root).free / 1e6
        if free_mb < self.min_free_mb:
            if not self.paused:
                log.error("disk has %.0f MB free (< %.0f): recording paused", free_mb, self.min_free_mb)
            self.paused = True
            self.buf.clear()
            return
        self.paused = False
        for name, lines in self.buf.items():
            if lines:
                with gzip.open(self.root / name, "ab", compresslevel=6) as f:
                    f.write(("\n".join(lines) + "\n").encode())
        self.buf.clear()

    def append_meta(self, rows: list[dict]) -> None:
        if rows:
            with open(self.root / "markets.jsonl", "a") as f:
                for r in rows:
                    f.write(json.dumps(r, separators=(",", ":")) + "\n")


# ═══════════════════════════════════════════════════════════════════════════════
# The watcher
# ═══════════════════════════════════════════════════════════════════════════════

class Shadow:
    def __init__(self, session: aiohttp.ClientSession, data_dir: "Path | None", max_days: float,
                 min_free_mb: float = 300.0, markets_every: float = 600.0, surface_every: int = 5,
                 coins: Iterable[str] = DEFAULT_COINS):
        self.session = session
        self.coins = tuple(coins)
        self.feed = OptionsFeed(session)
        self.rec = Recorder(data_dir, min_free_mb) if data_dir else None
        self.max_days = max_days
        self.markets_every = markets_every
        self.surface_every = surface_every
        self.markets: dict[str, PriceMarket] = {}
        self.refused: dict[str, int] = {}
        self.surfaces: dict[str, Surface] = {}
        self.reports: dict[str, list[SliceReport]] = {}
        self.anomalous: dict[str, dict[float, bool]] = {}
        self.rv: dict[str, float] = {}
        self.tops: dict[str, Top] = {}
        self.cycles = 0
        self._next_markets = 0.0
        self._next_rv = 0.0
        self._known: set[str] = set()
        if data_dir and (data_dir / "markets.jsonl").exists():
            for line in open(data_dir / "markets.jsonl"):
                try:
                    self._known.add(json.loads(line)["id"])
                except (ValueError, KeyError):
                    pass

    async def _json(self, method: str, url: str, **kw):
        async with self.session.request(method, url, timeout=aiohttp.ClientTimeout(total=30),
                                        headers={"Accept-Encoding": "gzip"}, **kw) as r:
            if r.status != 200:
                raise RuntimeError(f"HTTP {r.status} from {url}")
            return await r.json(content_type=None)

    async def refresh_markets(self, now: float) -> None:
        events: list[dict] = []
        for coin in self.coins:
            for slug in SERIES[coin]:
                try:
                    events.extend(await self._json("GET", f"{GAMMA}/events", params={
                        "series_slug": slug, "closed": "false", "limit": 50}))
                except Exception as exc:  # noqa: BLE001
                    log.warning("Gamma series %s: %s", slug, exc)
        got, refused = select(events, now, 0.0, self.max_days)
        if not got and self.markets:
            log.warning("Gamma returned no in-scope market; keeping the previous %d", len(self.markets))
            return
        self.markets = {m.condition_id: m for m in got}
        self.refused = refused
        new = [market_meta(m) for m in self.markets.values() if short_id(m.condition_id) not in self._known]
        self._known.update(r["id"] for r in new)
        if self.rec:
            self.rec.append_meta(new)
        if refused:
            log.info("markets: %d in scope, refused %s", len(got), refused)

    async def books(self, tokens: list[str]) -> dict[str, Top]:
        out: dict[str, Top] = {}
        for i in range(0, len(tokens), 100):
            chunk = tokens[i:i + 100]
            try:
                rows = await self._json("POST", f"{CLOB}/books", json=[{"token_id": t} for t in chunk])
            except Exception as exc:  # noqa: BLE001
                log.warning("books %d-%d: %s", i, i + len(chunk), exc)
                continue
            for b in rows or []:
                out[str(b.get("asset_id"))] = top_of_book(b)
        return out

    async def cycle(self) -> dict:
        t0 = time.time()
        now = t0
        if now >= self._next_markets:
            await self.refresh_markets(now)
            self._next_markets = now + self.markets_every
        if now >= self._next_rv:
            for coin in self.coins:
                try:
                    rv = await self.feed.realized_vol(coin, 7)
                    if rv:
                        self.rv[coin] = rv
                except Exception as exc:  # noqa: BLE001
                    log.warning("realized vol %s: %s", coin, exc)
            self._next_rv = now + 1800.0
        spot = await self.feed.spot(self.coins)
        chains = await asyncio.gather(*(self.feed.chain(c, now) for c in self.coins))
        errors: dict[str, dict] = {}
        ratios: dict[str, dict] = {}
        for coin, (quotes, errs) in zip(self.coins, chains):
            if errs:
                errors[coin] = errs
            if coin not in spot:
                continue
            ratios[coin] = venue_ratios(quotes, spot[coin])
            surf, reps = build_surface(coin, quotes, spot[coin], now, FIT_VENUES[coin],
                                       venue_ratio=ratios[coin], previous=self.surfaces.get(coin))
            self.surfaces[coin], self.reports[coin] = surf, reps
            self.anomalous[coin] = anomalies(coin, reps)
        if self.rec and self.surfaces:
            write_feed(self.rec.root / FEED_NAME,
                       feed_payload(now, self.surfaces, self.anomalous, self.markets.values()))
        tops = await self.books([m.yes_token for m in self.markets.values()])
        self.tops = tops
        rows = 0
        for pm in self.markets.values():
            surf = self.surfaces.get(pm.coin)
            top = tops.get(pm.yes_token)
            if surf is None or top is None or pm.expiry_ts <= now:
                continue
            pq = pm.fair(surf)
            if pq is None or is_dead(pq, top):
                continue
            flags = market_flags(pm, surf, self.anomalous.get(pm.coin, {}))
            if self.rec:
                self.rec.add("snap", snapshot_row(now, pm, pq, top, surf.forward(pm.expiry_ts),
                                                  surf.atm_iv(pm.expiry_ts), flags))
            rows += 1
        self.cycles += 1
        stats = {"t": int(now), "kind": "cycle", "dur": round(time.time() - t0, 2), "rows": rows,
                 "markets": len(self.markets), "spot": spot, "errors": errors,
                 "rv": {k: round(v, 4) for k, v in self.rv.items()},
                 "ratio": {c: {v: round(x, 6) for v, x in r.items()} for c, r in ratios.items()},
                 "slices": {c: sum(1 for r in reps if r.ok) for c, reps in self.reports.items()},
                 "bad": {c: [f"{time.strftime('%d%b', time.gmtime(r.expiry_ts))}: {r.reason}"
                             for r in reps if not r.ok] for c, reps in self.reports.items()},
                 "anom": {c: sum(v.values()) for c, v in self.anomalous.items()}}
        if self.rec:
            self.rec.add("cycle", stats)
            if self.cycles % self.surface_every == 1:
                for coin, surf in self.surfaces.items():
                    rep = {r.expiry_ts: r for r in self.reports.get(coin, [])}
                    for s in surf.slices:
                        r = rep.get(s.expiry_ts)
                        self.rec.add("surf", {
                            "t": int(now), "coin": coin, "exp": s.expiry_ts, "F": s.forward,
                            "svi": [round(x, 8) for x in s.svi.as_tuple()], "n": s.n_quotes,
                            "rmse": round(s.rmse_iv, 5), "atm": None if r is None else r.atm_iv,
                            "venues": {} if r is None else {k: (None if v is None else round(v, 4))
                                                            for k, v in r.venues.items()},
                            "anom": self.anomalous.get(coin, {}).get(s.expiry_ts, False)})
            if self.cycles % 5 == 0:
                self.rec.flush()
        return stats


async def run(args) -> None:
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for s in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(s, stop.set)
    conn = aiohttp.TCPConnector(limit=16, ttl_dns_cache=300)
    async with aiohttp.ClientSession(connector=conn) as session:
        shadow = Shadow(session, Path(args.data_dir), args.max_days, args.min_free_mb,
                        coins=_coins(args.coins))
        hb = Path(args.data_dir) / "heartbeat.json"
        while not stop.is_set():
            started = time.time()
            try:
                stats = await asyncio.wait_for(shadow.cycle(), timeout=args.every * 3)
                hb.write_text(json.dumps(stats))
                if shadow.cycles % 10 == 1:
                    log.info("cycle %d: %d rows from %d markets in %.1fs; slices %s; anomalous %s; errors %s",
                             shadow.cycles, stats["rows"], stats["markets"], stats["dur"],
                             stats["slices"], stats["anom"], stats["errors"] or "none")
            except Exception as exc:  # noqa: BLE001 — a bad cycle is logged, the watch goes on
                log.exception("cycle failed: %s", exc)
            delay = max(1.0, args.every - (time.time() - started))
            try:
                await asyncio.wait_for(stop.wait(), timeout=delay)
            except asyncio.TimeoutError:
                pass
        if shadow.rec:
            shadow.rec.flush()
    log.info("stopped")


async def snapshot(args) -> None:
    async with aiohttp.ClientSession() as session:
        shadow = Shadow(session, None, args.max_days, coins=_coins(args.coins))
        stats = await shadow.cycle()
        params = sig.Params.from_env()
        print(f"\n{len(shadow.markets)} markets in scope; refused {shadow.refused or 'none'}; "
              f"cycle {stats['dur']} s; errors {stats['errors'] or 'none'}")
        for coin in shadow.coins:
            surf = shadow.surfaces.get(coin)
            if surf is None:
                continue
            print(f"\n== {coin}  spot {surf.spot:,.4f}  ratios {stats['ratio'].get(coin)}  RV7d {shadow.rv.get(coin)}")
            for r in shadow.reports.get(coin, []):
                ven = " ".join(f"{k}={v:.3f}" for k, v in sorted(r.venues.items()) if v is not None)
                flag = " ANOMALY" if shadow.anomalous.get(coin, {}).get(r.expiry_ts) else ""
                state = f"atm {r.atm_iv:.3f} rmse {r.rmse_iv:.4f}" if r.ok else f"REFUSED: {r.reason}"
                print(f"   {time.strftime('%d%b %H:%M', time.gmtime(r.expiry_ts))}  n={r.n_quotes:3d}  "
                      f"{state}  | {ven}{flag}")
        tops = shadow.tops
        rows = []
        for pm in shadow.markets.values():
            surf, top = shadow.surfaces.get(pm.coin), tops.get(pm.yes_token)
            if surf is None or top is None or top.bid is None or top.ask is None:
                continue
            pq = pm.fair(surf)
            if pq is None:
                continue
            mid = 0.5 * (top.bid + top.ask)
            book = sig.Book(top.bid, top.ask, top.bid_size, top.ask_size, pm.tick)
            ent = sig.entries(pq, book, pm.fee_rate, params)
            rows.append((abs(mid - pq), pm, pq, top, ent))
        rows.sort(key=lambda x: x[0], reverse=True)
        print(f"\nMarkets furthest from fair (of {len(rows)} with a two-sided book):")
        for gap, pm, pq, top, ent in rows[:args.top]:
            e = ent[0] if ent else None
            what = f"{e.side} {e.mode} @ {e.price:.3f} edge {e.edge:+.3f}" if e else "-"
            if e and pm.days_left(time.time()) * 24.0 < params.min_time_to_end_h:
                what += f" (under {params.min_time_to_end_h:g} h left: E1 would not enter)"
            print(f"   {pm.question[:62]:62} {pm.days_left(time.time()):4.1f}d  P_Q {pq:.3f}  "
                  f"book {top.bid:.3f}/{top.ask:.3f}  -> {what}")


# ═══════════════════════════════════════════════════════════════════════════════
# Report
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class Series:
    meta: dict
    t:  list = field(default_factory=list)
    pq: list = field(default_factory=list)
    bb: list = field(default_factory=list)
    ba: list = field(default_factory=list)
    bs: list = field(default_factory=list)
    as_: list = field(default_factory=list)
    fl: list = field(default_factory=list)
    F: list = field(default_factory=list)
    iv: list = field(default_factory=list)


def load_record(data_dir: Path, step: int, since: float = 0.0,
                until: float = float("inf")) -> "tuple[dict[str, Series], list[dict]]":
    """Snapshots thinned to one per `step` seconds per market, plus the cycle rows;
    only those from `since` on and before `until`."""
    day0 = time.strftime("%Y%m%d", time.gmtime(since)) if since else ""
    day1 = time.strftime("%Y%m%d", time.gmtime(until)) if until < float("inf") else "99999999"
    meta = {}
    for line in open(data_dir / "markets.jsonl"):
        try:
            m = json.loads(line)
            meta[m["id"]] = m
        except (ValueError, KeyError):
            continue
    series: dict[str, Series] = {}
    last: dict[str, int] = {}
    for path in sorted(data_dir.glob("snap-*.jsonl.gz")):
        if not day0 <= _file_day(path) <= day1:
            continue
        with gzip.open(path, "rt") as f:
            for line in f:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                mid = r.get("id")
                if mid not in meta or not since <= int(r["t"]) < until:
                    continue
                slot = int(r["t"]) // step
                if last.get(mid) == slot:
                    continue
                last[mid] = slot
                s = series.setdefault(mid, Series(meta[mid]))
                s.t.append(int(r["t"]))
                s.pq.append(float(r["pq"]))
                s.bb.append(r.get("bb"))
                s.ba.append(r.get("ba"))
                s.bs.append(float(r.get("bs") or 0.0))
                s.as_.append(float(r.get("as") or 0.0))
                s.fl.append(r.get("fl") or "")
                s.F.append(r.get("F"))
                s.iv.append(r.get("iv"))
    cycles = []
    for path in sorted(data_dir.glob("cycle-*.jsonl.gz")):
        if not day0 <= _file_day(path) <= day1:
            continue
        with gzip.open(path, "rt") as f:
            for line in f:
                try:
                    c = json.loads(line)
                except ValueError:
                    continue
                if since <= int(c.get("t", 0)) < until:
                    cycles.append(c)
    return series, cycles


def _file_day(path: Path) -> str:
    """'20261210' from 'snap-20261210.jsonl.gz'."""
    return path.name.split("-", 1)[1][:8]


async def fetch_outcomes(session: aiohttp.ClientSession, cids: list[str], cache: Path) -> dict[str, int]:
    """condition id -> 1 if YES won, 0 if NO won, for markets Gamma reports as settled."""
    got: dict[str, int] = json.loads(cache.read_text()) if cache.exists() else {}
    todo = [c for c in cids if c not in got]
    for i in range(0, len(todo), 20):
        params = [("closed", "true")] + [("condition_ids", c) for c in todo[i:i + 20]]
        try:
            async with session.get(f"{GAMMA}/markets", params=params,
                                   timeout=aiohttp.ClientTimeout(total=30)) as r:
                rows = await r.json(content_type=None) if r.status == 200 else []
        except Exception as exc:  # noqa: BLE001
            log.warning("outcomes: %s", exc)
            continue
        for m in rows or []:
            try:
                prices = [float(x) for x in json.loads(m.get("outcomePrices") or "[]")]
            except (TypeError, ValueError):
                continue
            if len(prices) == 2 and max(prices) >= 0.99:
                got[m["conditionId"]] = 1 if prices[0] >= 0.99 else 0
    cache.write_text(json.dumps(got))
    return got


async def fetch_trades(session: aiohttp.ClientSession, cid: str, since: float,
                       max_pages: int = 40) -> list[tuple[float, str, float]]:
    """(timestamp, outcome 'Yes'/'No', price) of the market's trades back to `since`, newest first."""
    out: list[tuple[float, str, float]] = []
    cursor = None
    for _ in range(max_pages):
        params = {"condition": cid, "limit": 500}
        if cursor:
            params["cursor"] = cursor
        try:
            async with session.get(f"{DATA_API}/v2/trades", params=params,
                                   timeout=aiohttp.ClientTimeout(total=30)) as r:
                j = await r.json(content_type=None) if r.status == 200 else {}
        except Exception as exc:  # noqa: BLE001
            log.warning("trades %s: %s", cid[:12], exc)
            break
        rows = j.get("data") or []
        for t in rows:
            out.append((float(t["timestamp"]), str(t.get("outcome")), float(t["price"])))
        cursor = (j.get("pagination") or {}).get("next_cursor")
        if not rows or not cursor or float(rows[-1]["timestamp"]) < since:
            break
    return out


def maker_filled(trades: Iterable[tuple[float, str, float]], side: str, price: float,
                 t_from: float, t_to: float) -> "float | None":
    """
    When a resting bid at `price` for `side` would have filled: the first trade in
    (t_from, t_to] strictly through it - that token sold below our bid, or the
    other token bought above 1 - bid, which the book would have matched against
    us first. Strictly through, because at our own price we may have been
    behind the queue.
    """
    hits = [ts for ts, outcome, px in trades if t_from < ts <= t_to and (
        (outcome == side.capitalize() and px < price - 1e-9)
        or (outcome != side.capitalize() and px > 1.0 - price + 1e-9))]
    return min(hits) if hits else None


@dataclass
class SimPosition:
    mid: str
    side: str
    mode: str
    shares: float
    cost: float
    edge: float
    opened: float
    direction: int
    coin: str
    expiry: float
    ev_neg: int = 0
    ask: "float | None" = None      # exit_mode "maker": the offer resting, and since when
    ask_since: float = 0.0


@dataclass
class SimResult:
    trades: list = field(default_factory=list)       # dicts per closed position
    capital_seconds: float = 0.0
    maker_posts: int = 0
    maker_fills: int = 0
    open_end: int = 0
    open_positions: list = field(default_factory=list)   # SimPosition still held at the end


def simulate(series: dict[str, Series], outcomes: dict[str, int], trades: dict[str, list],
             params: sig.Params, now: float, allow_maker: bool = True, allow_taker: bool = True,
             min_days: float = 0.0, ev_persist: int = 3, at_top_only: bool = False,
             tail: float = 0.0, no_exits: bool = False) -> SimResult:
    """
    The E1 rules replayed in time order on the thinned record. Takers fill at the
    recorded ask, up to its size; makers rest at the E1 price and fill on the first
    later trade through it (maker_filled), are re-priced on a fair-value move
    (needs_requote), and are cancelled at the entry cut-off. Exits as a taker at
    the recorded bid with the fee, or at resolution. Bankroll = the budget.
    Resting bids count against the caps as if filled: fills come together when
    the price runs through the bids (2026-12-09: three BTC bids on one expiry,
    each posted while the others were unfilled), so a cap that waits for the
    fill caps nothing.

    min_days: no entry, and no bid left resting, under that many days before
    expiry (a fill is an entry). at_top_only: a maker bid only where it would be
    the best bid (best bid + tick with the edge), never resting under the book
    at fair - edge; one that is outbid is cancelled and may re-enter. tail > 0:
    enter only where P_Q or 1 - P_Q is under `tail`. no_exits: every position is
    held to resolution, the yardstick for the exit rules.

    params.exit_mode "maker": a position is only ever offered (sig.exit_ask), and
    sold when a later trade went through the offer; the rest is held to resolution.
    params.max_lean_usdc: what a 1 % move may cost the open book and the resting
    bids together (sig.lean_per_share, at each market's last look).
    """
    res = SimResult()
    cut_h = max(params.min_time_to_end_h, 24.0 * min_days)
    events: list[tuple[int, str, int]] = []
    for mid, s in series.items():
        for i, t in enumerate(s.t):
            events.append((t, mid, i))
    events.sort()
    open_: dict[str, SimPosition] = {}
    resting: dict[str, dict] = {}
    leans: dict[str, float] = {}                    # market → what a YES share gains on +1 %
    last_t = events[0][0] if events else now

    def close(p: SimPosition, t: float, proceeds: float, why: str) -> None:
        pnl = (proceeds - p.cost) * p.shares
        res.trades.append({"mid": p.mid, "coin": p.coin, "side": p.side, "mode": p.mode,
                           "shares": p.shares, "cost": p.cost, "proceeds": proceeds, "pnl": pnl,
                           "edge": p.edge, "opened": p.opened, "closed": t, "why": why})
        open_.pop(p.mid, None)

    def exposures() -> list[sig.Exposure]:
        held = [sig.Exposure(p.coin, p.direction, p.expiry, p.cost * p.shares) for p in open_.values()]
        bids = [sig.Exposure(series[k].meta["coin"], r["dir"], series[k].meta["exp"], r["price"] * r["shares"])
                for k, r in resting.items()]
        return held + bids

    for t, mid, i in events:
        res.capital_seconds += sum(p.cost * p.shares for p in open_.values()) * max(0, t - last_t)
        last_t = t
        # Resolutions of anything whose expiry has passed.
        for p in [p for p in open_.values() if p.expiry <= t]:
            m = series[p.mid].meta
            y = outcomes.get(m["cid"])
            if y is not None:
                win = (y == 1) == (p.side == "YES")
                close(p, p.expiry, 1.0 if win else 0.0, "resolution")
        s = series[mid]
        m = s.meta
        bb, ba, pq = s.bb[i], s.ba[i], s.pq[i]
        if bb is None or ba is None:
            continue
        hours_left = (m["exp"] - t) / 3600.0
        fee = float(m.get("fee") or 0.0)
        yes_book = sig.Book(bb, ba, s.bs[i], s.as_[i], float(m.get("tick") or 0.001))
        if params.max_lean_usdc > 0.0:
            leans[mid] = sig.lean_per_share(m["coin"], m.get("lo"), m.get("hi"), s.F[i] or 0.0, s.iv[i] or 0.0,
                                            hours_left)
        # 1. An open position: exit?
        p = open_.get(mid)
        if p is not None and no_exits:
            continue
        if p is not None and params.exit_mode == "maker":
            # An offer of one token is a bid for the other at 1 - price.
            sold_at = None if p.ask is None else maker_filled(
                trades.get(m["cid"], []), "NO" if p.side == "YES" else "YES", 1.0 - p.ask, p.ask_since, t)
            if sold_at is not None:
                close(p, sold_at, p.ask, "own offer")
                continue
            own = yes_book if p.side == "YES" else yes_book.mirrored()
            value = sig.token_value(pq if p.side == "YES" else 1.0 - pq, own, params.fair_weight)
            p.ask, p.ask_since = sig.exit_ask(value, own, params.exit_edge), t
            continue
        if p is not None:
            p_win = pq if p.side == "YES" else 1.0 - pq
            bid = bb if p.side == "YES" else 1.0 - ba
            call = sig.exit_decision(p.cost, p.edge, p_win, bid, fee, hours_left, params)
            if call.exit and call.reason == "ev-negative":
                p.ev_neg += 1
                if p.ev_neg < ev_persist:
                    continue
            elif not call.exit:
                p.ev_neg = 0
                continue
            close(p, t, bid - sig.taker_fee(bid, fee), call.reason)
            continue
        # 2. A resting maker bid: filled since the last look, or re-priced?
        r = resting.get(mid)
        if r is not None:
            filled_at = maker_filled(trades.get(m["cid"], []), r["side"], r["price"], r["since"], t)
            if filled_at is not None:
                res.maker_fills += 1
                resting.pop(mid)
                open_[mid] = SimPosition(mid, r["side"], "maker", r["shares"], r["price"], r["edge"],
                                         filled_at, r["dir"], m["coin"], m["exp"])
                continue
            fair_now = (pq if r["side"] == "YES" else 1.0 - pq) - sig.vrp_buffer(
                pq if r["side"] == "YES" else 1.0 - pq, params)
            book = yes_book if r["side"] == "YES" else yes_book.mirrored()
            outbid = at_top_only and book.bid is not None and r["price"] < book.bid - 1e-9
            if hours_left < cut_h or "a" in s.fl[i] or outbid or sig.needs_requote(
                    r["fair"], fair_now, r["price"], book, params):
                resting.pop(mid)
            else:
                r["since"] = t
                continue
        # 3. A new entry.
        if hours_left < cut_h or "a" in s.fl[i]:
            continue
        if tail > 0.0 and min(pq, 1.0 - pq) >= tail:
            continue
        for e in sig.entries(pq, yes_book, fee, params):
            if (e.mode == "maker" and not allow_maker) or (e.mode == "taker" and not allow_taker):
                continue
            if e.mode == "maker" and at_top_only and not at_top(e, yes_book):
                continue
            dirn = sig.direction(m["kind"], e.side, m.get("lo"), m.get("hi"),
                                 s.F[i] or 0.5 * ((m.get("lo") or 0.0) + (m.get("hi") or 0.0)))
            room = sig.room_usdc(exposures(), m["coin"], dirn, m["exp"], params)
            shares = sig.size_shares(e, params.budget_usdc, params, room)
            if params.max_lean_usdc > 0.0 and shares > 0:
                lean = (sum(leans.get(k, 0.0) * x.shares * (1 if x.side == "YES" else -1) for k, x in open_.items())
                        + sum(leans.get(k, 0.0) * r["shares"] * (1 if r["side"] == "YES" else -1)
                              for k, r in resting.items()))
                each = leans[mid] * (1 if e.side == "YES" else -1)
                shares = math.floor(min(shares, sig.lean_room_shares(lean, each, params.max_lean_usdc)) * 100) / 100
                if shares < params.min_shares:
                    continue
            if e.mode == "taker":
                avail = s.as_[i] if e.side == "YES" else s.bs[i]
                shares = min(shares, math.floor(avail * 100) / 100)
                if shares < params.min_shares:
                    continue
                open_[mid] = SimPosition(mid, e.side, "taker", shares, e.cost, e.edge, t, dirn,
                                         m["coin"], m["exp"])
                break
            if shares <= 0:
                continue
            res.maker_posts += 1
            resting[mid] = {"side": e.side, "price": e.price, "shares": shares, "edge": e.edge,
                            "fair": e.p_win - sig.vrp_buffer(e.p_win, params), "since": t, "dir": dirn}
            break
    for p in list(open_.values()):
        y = outcomes.get(series[p.mid].meta["cid"])
        if y is not None and p.expiry <= now:
            # Held from the record's last look to the settlement.
            res.capital_seconds += p.cost * p.shares * max(0.0, p.expiry - last_t)
            close(p, p.expiry, 1.0 if (y == 1) == (p.side == "YES") else 0.0, "resolution")
    res.open_positions = list(open_.values())
    res.open_end = len(open_)
    return res


def mark_open(series: dict[str, Series], positions: Iterable[SimPosition]) -> "tuple[float, float, float]":
    """
    (cost, value if sold at the last recorded bid after the fee, value at the last
    P_Q) of positions still held, in USDC: what the open book is worth now.
    """
    cost = at_bid = at_fair = 0.0
    for p in positions:
        s = series[p.mid]
        fee = float(s.meta.get("fee") or 0.0)
        i = next((j for j in range(len(s.t) - 1, -1, -1) if s.bb[j] is not None and s.ba[j] is not None), None)
        cost += p.cost * p.shares
        if i is None:
            continue
        bid = s.bb[i] if p.side == "YES" else 1.0 - s.ba[i]
        fair = s.pq[i] if p.side == "YES" else 1.0 - s.pq[i]
        at_bid += (bid - sig.taker_fee(bid, fee)) * p.shares
        at_fair += fair * p.shares
    return cost, at_bid, at_fair


at_top = sig.at_top


def _cents(xs: list) -> "tuple[int, float, float, float]":
    """(n, mean, median |x|, p90 |x|), in cents."""
    if not xs:
        return 0, float("nan"), float("nan"), float("nan")
    a = np.abs(np.asarray(xs, dtype=float))
    return (len(xs), 100.0 * float(np.mean(xs)), 100.0 * float(np.median(a)),
            100.0 * float(np.percentile(a, 90)))


PQ_BUCKETS = ((0.0, 0.05), (0.05, 0.2), (0.2, 0.5), (0.5, 0.8), (0.8, 0.95), (0.95, 1.0))


def gap_table(series: dict[str, Series], max_spread: float = 0.05) -> "tuple[list, list]":
    """
    The gap mid - P_Q by book width, and in books tight enough to trade by P_Q:
    rows of (label, n, mean, median |gap|, p90 |gap|) in cents. Most of the big
    gaps sit in wide books, whose mid is no price anyone pays.
    """
    by_w: dict[str, list] = defaultdict(list)
    by_pq: dict[str, list] = defaultdict(list)
    for s in series.values():
        for pq, bb, ba in zip(s.pq, s.bb, s.ba):
            if bb is None or ba is None:
                continue
            g, w = 0.5 * (bb + ba) - pq, ba - bb
            by_w["spread <= 2c" if w <= 0.02 + 1e-9 else "spread 2-5c" if w <= 0.05 + 1e-9
                 else "spread > 5c"].append(g)
            if w <= max_spread + 1e-9:
                lo, hi = next(b for b in PQ_BUCKETS if pq < b[1] or b[1] == 1.0)
                by_pq[f"P_Q {lo:.2f}-{hi:.2f}"].append(g)
    w_rows = [(k, *_cents(by_w[k])) for k in ("spread <= 2c", "spread 2-5c", "spread > 5c")]
    pq_rows = [(k, *_cents(by_pq[k])) for k in (f"P_Q {lo:.2f}-{hi:.2f}" for lo, hi in PQ_BUCKETS)]
    return w_rows, pq_rows


def gap_closure(series: dict[str, Series], horizons_h: Iterable[float] = (1, 3, 6), step: int = 300,
                max_spread: float = 0.05, min_hours: float = 6.0) -> list[dict]:
    """
    How fast the gap g = mid - P_Q closes in books tight enough to trade, and
    which price closes it. Per horizon H: OLS slopes, on the gap at the start, of
    the gap's change, the mid's change and P_Q's change over H. A gap slope of -1
    is a gap closed in H; mid minus P_Q slope equals it. Both prices drift
    together with time and the underlying, so the mid moving toward P_Q is not
    convergence by itself: the gap's own change is. Pairs need a tight book at
    both ends and min_hours left at the end. The half-life assumes geometric
    decay at that horizon; differing half-lives by horizon mean a fast part (mid
    noise) and a slow part.
    """
    out = []
    for H in horizons_h:
        lag = int(round(H * 3600.0 / step))
        g0, dg, dm, dq = [], [], [], []
        for s in series.values():
            idx = {t // step: i for i, t in enumerate(s.t)}
            for i, t in enumerate(s.t):
                j = idx.get(t // step + lag)
                if j is None or None in (s.bb[i], s.ba[i], s.bb[j], s.ba[j]):
                    continue
                if max(s.ba[i] - s.bb[i], s.ba[j] - s.bb[j]) > max_spread + 1e-9:
                    continue
                if (s.meta["exp"] - s.t[j]) / 3600.0 < min_hours:
                    continue
                m0, m1 = 0.5 * (s.bb[i] + s.ba[i]), 0.5 * (s.bb[j] + s.ba[j])
                g0.append(m0 - s.pq[i])
                dm.append(m1 - m0)
                dq.append(s.pq[j] - s.pq[i])
                dg.append((m1 - s.pq[j]) - (m0 - s.pq[i]))
        row: dict = {"h": H, "n": len(g0), "gap": None, "mid": None, "pq": None, "half_life_h": None}
        if len(g0) >= 30 and float(np.var(g0)) > 0.0:
            x = np.asarray(g0)
            row["gap"] = float(np.polyfit(x, np.asarray(dg), 1)[0])
            row["mid"] = float(np.polyfit(x, np.asarray(dm), 1)[0])
            row["pq"] = float(np.polyfit(x, np.asarray(dq), 1)[0])
            b = row["gap"]
            if -1.0 < b < 0.0:
                row["half_life_h"] = H * math.log(0.5) / math.log(1.0 + b)
        out.append(row)
    return out


def entry_shares(series: dict[str, Series], params: sig.Params) -> Counter:
    """
    For the snapshots E1 may enter (book within max_spread, min_time_to_end_h
    out, surface not anomalous): the best entry on offer. A maker bid either
    improves the book (best bid + tick with the edge) or rests under it at
    fair - edge, filling only if the price comes down to it.
    """
    c: Counter = Counter()
    for s in series.values():
        tick = float(s.meta.get("tick") or 0.001)
        fee = float(s.meta.get("fee") or 0.0)
        for i, t in enumerate(s.t):
            bb, ba = s.bb[i], s.ba[i]
            if bb is None or ba is None or ba - bb > params.max_spread + 1e-9:
                continue
            if (s.meta["exp"] - t) / 3600.0 < params.min_time_to_end_h or "a" in s.fl[i]:
                continue
            c["eligible"] += 1
            yes = sig.Book(bb, ba, tick=tick)
            got = sig.entries(s.pq[i], yes, fee, params)
            if any(e.mode == "taker" for e in got):
                c["taker"] += 1
            elif any(e.mode == "maker" and at_top(e, yes) for e in got):
                c["maker at the best bid"] += 1
            elif got:
                c["maker under the bid"] += 1
            else:
                c["none"] += 1
    return c


def at_horizon(s: Series, t_target: float, tol: float) -> "int | None":
    best, gap = None, tol
    for i, t in enumerate(s.t):
        d = abs(t - t_target)
        if d <= gap and s.bb[i] is not None and s.ba[i] is not None:
            best, gap = i, d
    return best


def report_text(series: dict[str, Series], cycles: list[dict], outcomes: dict[str, int],
                sims: dict[str, SimResult], now: float, params: "sig.Params | None" = None,
                step: int = 300) -> str:
    out = []
    resolved = {k: s for k, s in series.items() if s.meta["cid"] in outcomes}
    days = (max((s.t[-1] for s in series.values()), default=now) -
            min((s.t[0] for s in series.values()), default=now)) / 86400.0
    out.append(f"Record: {len(series)} markets over {days:.1f} days, {len(resolved)} resolved, "
               f"{len(cycles)} cycles.")
    # 1. Brier by horizon.
    out.append("\n1) Brier score, P_Q vs Polymarket mid (lower is better):")
    out.append("   horizon     n   Brier P_Q   Brier mid   P_Q better")
    cal_pq, cal_vrp, cal_y = [], [], []
    rv_by_coin = _rv_by_coin(cycles)
    for h in HORIZONS_H:
        pq_l, mid_l, y_l = [], [], []
        for s in resolved.values():
            i = at_horizon(s, s.meta["exp"] - h * 3600.0, 900.0)
            if i is None:
                continue
            y = outcomes[s.meta["cid"]]
            pq_l.append(s.pq[i])
            mid_l.append(0.5 * (s.bb[i] + s.ba[i]))
            y_l.append(y)
            if h == 24:
                cal_pq.append(s.pq[i])
                cal_vrp.append(_vrp_at(s, i, rv_by_coin))
                cal_y.append(y)
        if pq_l:
            bq, bm = brier(pq_l, y_l), brier(mid_l, y_l)
            out.append(f"   {h:4d} h  {len(y_l):6d}   {bq:9.5f}   {bm:9.5f}   {'yes' if bq < bm else 'no'}")
    params = params or sig.Params()
    # 2. Where the gaps are.
    w_rows, pq_rows = gap_table(series, params.max_spread)
    out.append("\n2) Gap = mid - P_Q, in cents (snapshots thinned per market):")
    out.append("                         n      mean   median|g|   p90|g|")
    for label, n, mean, med, p90 in w_rows + [("-- tradeable books by P_Q:", 0, 0, 0, 0)] + pq_rows:
        if label.startswith("--"):
            out.append(f"   {label}")
            continue
        out.append(f"   {label:18} {n:7d}  {mean:+7.2f}   {med:8.2f}  {p90:7.2f}")
    # 3. Convergence.
    out.append(f"\n3) Gap closure in tradeable books (spread <= {100 * params.max_spread:g} c, "
               f">= 6 h left), slopes on the starting gap:")
    out.append("   horizon       n    gap closed   mid -> P_Q   P_Q -> mid   half-life")
    for r in gap_closure(series, step=step, max_spread=params.max_spread):
        if r["gap"] is None:
            out.append(f"   {r['h']:4g} h  {r['n']:7d}    too few pairs")
            continue
        hl = "n/a" if r["half_life_h"] is None else f"{r['half_life_h']:.1f} h"
        out.append(f"   {r['h']:4g} h  {r['n']:7d}    {-100 * r['gap']:8.1f} %   {-r['mid']:+9.3f}   "
                   f"{r['pq']:+9.3f}   {hl:>9}")
    out.append("   (mid -> P_Q +1: the mid alone closes the gap; P_Q -> mid +1: P_Q alone does. "
               "Same sign: both moved together.)")
    # 4. Calibration.
    if len(cal_y) >= 30:
        cal = fit_calibration(cal_pq, cal_vrp, cal_y)
        out.append(f"\n4) Q->P calibration at 24 h ({cal.n} markets): alpha {cal.alpha:+.3f}, "
                   f"beta {cal.beta:.3f}, gamma {cal.gamma:+.3f}")
    else:
        out.append(f"\n4) Q->P calibration: {len(cal_y)} resolved markets at 24 h, 30 needed")
    # 5. Entry opportunities.
    shares = entry_shares(series, params)
    elig = shares.pop("eligible", 0)
    if elig:
        parts = ", ".join(f"{k} {100.0 * v / elig:.1f}%" for k, v in shares.most_common())
        out.append(f"\n5) Snapshots E1 may enter ({elig}): best entry on offer: {parts}")
    # 6. Simulation.
    out.append("\n6) E1 replayed on the record (bankroll = OPTIONS_BUDGET_USDC):")
    out.append("   variant                      n    win%   P&L USDC   per trade   USDC-days   P&L/USDC-day  "
               "makers posted/filled  still open")
    for name, r in sims.items():
        pnl = sum(x["pnl"] for x in r.trades)
        n_t = len(r.trades)
        wins = sum(1 for x in r.trades if x["pnl"] > 0)
        cap_days = r.capital_seconds / 86400.0
        out.append(f"   {name:26} {n_t:4d}  {100.0 * wins / n_t if n_t else 0:5.1f}  {pnl:+9.2f}  "
                   f"{pnl / n_t if n_t else 0:+9.4f}  {cap_days:10.2f}  "
                   f"{pnl / cap_days if cap_days else 0:+12.4f}  {r.maker_posts}/{r.maker_fills}"
                   f"  {r.open_end}")
        by = defaultdict(lambda: [0, 0.0])
        for x in r.trades:
            k = (x["coin"], x["side"], x["mode"], x["why"])
            by[k][0] += 1
            by[k][1] += x["pnl"]
        for k, (cnt, p) in sorted(by.items(), key=lambda kv: kv[1][1]):
            out.append(f"       {' '.join(k):40} {cnt:4d}  {p:+8.2f}")
        if r.open_positions:
            cost, at_bid, at_fair = mark_open(series, r.open_positions)
            out.append(f"       still held: {len(r.open_positions)} positions, cost {cost:.2f}; "
                       f"worth {at_bid - cost:+.2f} sold at the bid, {at_fair - cost:+.2f} at P_Q")
    return "\n".join(out)


def _rv_by_coin(cycles: list[dict]) -> dict[str, list[tuple[int, float]]]:
    out: dict[str, list[tuple[int, float]]] = defaultdict(list)
    for c in cycles:
        for coin, v in (c.get("rv") or {}).items():
            out[coin].append((int(c["t"]), float(v)))
    return out


def _vrp_at(s: Series, i: int, rv_by_coin: dict) -> float:
    """VRP proxy at a snapshot: the market's ATM implied vol less the coin's latest
    7-day realized vol (spec M3, IV_ATM - RV_7d); 0 when either is missing."""
    iv = s.iv[i]
    rvs = rv_by_coin.get(s.meta["coin"]) or []
    if iv is None or not rvs:
        return 0.0
    k = bisect.bisect_right([t for t, _ in rvs], s.t[i]) - 1
    return float(iv) - rvs[k][1] if k >= 0 else 0.0


async def report(args) -> None:
    data = Path(args.data_dir)
    since = _since(args.since) if args.since else 0.0
    series, cycles = load_record(data, args.step, since)
    if not series:
        print("no snapshots recorded yet" + (f" since {args.since}" if since else ""))
        return
    if since:
        print(f"The record from {time.strftime('%Y-%m-%d %H:%M', time.gmtime(since))} UTC on only.")
    now = time.time()
    params = sig.Params.from_env()
    async with aiohttp.ClientSession() as session:
        expired = [s.meta["cid"] for s in series.values() if s.meta["exp"] < now - 3600]
        outcomes = await fetch_outcomes(session, expired, data / "outcomes.json")
        # Trades only for markets where a maker bid could have rested.
        trades: dict[str, list] = {}
        if not args.no_maker:
            need = {s.meta["cid"] for s in series.values()
                    if any(e.mode == "maker"
                           for pq, bb, ba in zip(s.pq[::6], s.bb[::6], s.ba[::6])
                           if bb is not None and ba is not None
                           for e in sig.entries(pq, sig.Book(bb, ba), s.meta.get("fee") or 0.0, params))}
            for cid in sorted(need)[:args.max_trade_markets]:
                first = min(s.t[0] for s in series.values() if s.meta["cid"] == cid)
                trades[cid] = await fetch_trades(session, cid, first)
    late = params.with_(min_time_to_end_h=2.0)
    sims = {
        "E1 maker+taker": simulate(series, outcomes, trades, params, now),
        "E2: >= 1 day, 1 per expiry": simulate(series, outcomes, trades,
                                               params.with_(max_per_expiry=E2_MAX_PER_EXPIRY), now,
                                               min_days=E2_MIN_DAYS),
        "taker only (band)": simulate(series, outcomes, trades, params, now, allow_maker=False),
        "taker only (no band)": simulate(series, outcomes, trades, params.with_(taker_band=0.5), now,
                                         allow_maker=False),
        "maker only": simulate(series, outcomes, trades, params, now, allow_taker=False),
        "E1, >= 1 day out": simulate(series, outcomes, trades, params, now, min_days=1.0),
        "maker at best bid only": simulate(series, outcomes, trades, params, now, at_top_only=True),
        "E1, cut-off 2 h": simulate(series, outcomes, trades, late, now),
        f"E1, tails (P_Q < {TAIL:g})": simulate(series, outcomes, trades, params, now, tail=TAIL),
        "best bid + tails + 2 h": simulate(series, outcomes, trades, late, now, at_top_only=True, tail=TAIL),
    }
    print(report_text(series, cycles, outcomes, sims, now, params, args.step))
    print("\nThe variants are replays of the record, chosen after seeing it: compare them, but trust none "
          f"out of sample. E2 was fixed at {E2_FIXED} UTC; only the record after it (--since {E2_FIXED}) "
          "tests it.")


# ═══════════════════════════════════════════════════════════════════════════════
# Variants of the live rules, replayed side by side
# ═══════════════════════════════════════════════════════════════════════════════

# The live guard as it ran from 2026-12-13 (polybot .env.switches): best bid only,
# 20 USDC, Kelly 0.5, 10 a position, 10 a coin and direction, 2 a coin and expiry.
LIVE_2026_12_13 = sig.Params(kelly_fraction=0.5, budget_usdc=20.0, max_pos_usdc=10.0,
                             max_underlying_usdc=10.0, max_per_expiry=2)


def variant_set(base: sig.Params, full: sig.Params) -> "dict[str, tuple[sig.Params, dict]]":
    """name -> (params, extra simulate arguments), every one bidding at the top only."""
    top = {"at_top_only": True}
    live_12_22 = full.with_(max_pos_usdc=10.0, min_edge_maker=0.05)
    return {
        "live 12-13":                 (base, top),
        "end: hold to resolution":    (base.with_(end_mode="hold"), top),
        "end: usual exits":           (base.with_(end_mode="rules"), top),
        "no take-profit":             (base.with_(exit_capture=99.0), top),
        "no take-profit, end hold":   (base.with_(exit_capture=99.0, end_mode="hold"), top),
        "take-profit at 100%":        (base.with_(exit_capture=1.0), top),
        "no exits at all":            (base, {**top, "no_exits": True}),
        "maker edge 3c":              (base.with_(min_edge_maker=0.03), top),
        "maker edge 5c":              (base.with_(min_edge_maker=0.05), top),
        "maker +5 ticks":             (base.with_(maker_ticks=5), top),
        "maker +10 ticks":            (base.with_(maker_ticks=10), top),
        "maker at the edge floor":    (base.with_(maker_ticks=1000), top),
        "taker 4c":                   (base.with_(min_edge_taker=0.04), top),
        "taker 3c":                   (base.with_(min_edge_taker=0.03), top),
        "taker 5c anywhere":          (base.with_(taker_band=0.5), top),
        "taker 4c anywhere":          (base.with_(taker_band=0.5, min_edge_taker=0.04), top),
        "full budget":                (full, top),
        "full budget, end hold":      (full.with_(end_mode="hold"), top),
        "full, end usual exits":      (full.with_(end_mode="rules"), top),
        "full, no take-profit":       (full.with_(exit_capture=99.0), top),
        "full, maker edge 3c":        (full.with_(min_edge_maker=0.03), top),
        "full, maker edge 5c":        (full.with_(min_edge_maker=0.05), top),
        "full, Kelly 0.35":           (full.with_(kelly_fraction=0.35), top),
        "full, 1 per expiry":         (full.with_(max_per_expiry=1), top),
        "full, 15 a direction":       (full.with_(max_underlying_usdc=15.0), top),
        "full, 10 a position":        (full.with_(max_pos_usdc=10.0), top),
        "full, 10 a position, 5c":    (full.with_(max_pos_usdc=10.0, min_edge_maker=0.05), top),
        "full, 10 a position, 6c":    (full.with_(max_pos_usdc=10.0, min_edge_maker=0.06), top),
        "full, 10 a position, 5c, hold": (full.with_(max_pos_usdc=10.0, min_edge_maker=0.05,
                                                     end_mode="hold"), top),
        # Live from 2026-12-30: sold only through its own offers, the whole book's lean capped.
        "live 12-30":                (live_12_22.with_(exit_mode="maker", max_lean_usdc=1.0, max_per_expiry=4), top),
        "live 12-30, no lean cap":   (live_12_22.with_(exit_mode="maker", max_per_expiry=4), top),
    }


def path_stats(trades: list[dict]) -> "tuple[float, float]":
    """(deepest fall of the cumulative P&L from its high, worst UTC day), by close time."""
    peak = cum = 0.0
    dd = 0.0
    by_day: dict[str, float] = defaultdict(float)
    for x in sorted(trades, key=lambda x: x["closed"]):
        cum += x["pnl"]
        peak = max(peak, cum)
        dd = min(dd, cum - peak)
        by_day[time.strftime("%m-%d", time.gmtime(x["closed"]))] += x["pnl"]
    return dd, min(by_day.values(), default=0.0)


def variants_text(label: str, sims: "dict[str, SimResult]", series: dict[str, Series]) -> str:
    out = [f"\n{label}",
           "   variant                     n  win%    P&L  per trade  max fall  worst day  "
           "maker posts/fills  takers  open (cost, at bid)"]
    for name, r in sims.items():
        pnl = sum(x["pnl"] for x in r.trades)
        n = len(r.trades)
        wins = sum(1 for x in r.trades if x["pnl"] > 0)
        dd, worst = path_stats(r.trades)
        takers = sum(1 for x in r.trades if x["mode"] == "taker")
        held = ""
        if r.open_positions:
            cost, at_bid, _ = mark_open(series, r.open_positions)
            held = f"{len(r.open_positions)} ({cost:.2f}, {at_bid - cost:+.2f})"
        out.append(f"   {name:26} {n:4d} {100.0 * wins / n if n else 0:5.1f} {pnl:+7.2f}  {pnl / n if n else 0:+8.3f}"
                   f"  {dd:+8.2f}  {worst:+9.2f}  {r.maker_posts:6d}/{r.maker_fills:<5d}  {takers:6d}  {held}")
        why = defaultdict(lambda: [0, 0.0])
        for x in r.trades:
            why[x["why"]][0] += 1
            why[x["why"]][1] += x["pnl"]
        out.append("       " + ", ".join(f"{k} {c} {p:+.2f}" for k, (c, p) in
                                          sorted(why.items(), key=lambda kv: kv[1][1])))
    return "\n".join(out)


async def cached_trades(session: aiohttp.ClientSession, cid: str, first: float, last_exp: float,
                        cache: Path) -> list[tuple[float, str, float]]:
    """fetch_trades, kept on disk once the market has ended so a rerun reads no API."""
    path = cache / f"{cid}.json.gz"
    if path.exists():
        try:
            with gzip.open(path, "rt") as f:
                row = json.load(f)
            fresh = row.get("complete") or float(row.get("t", 0)) >= time.time() - 600
            if fresh and float(row.get("since", float("inf"))) <= first:
                return [tuple(x) for x in row["trades"]]
        except (OSError, ValueError, KeyError):
            pass
    got = await fetch_trades(session, cid, first)
    try:
        cache.mkdir(parents=True, exist_ok=True)
        with gzip.open(path, "wt") as f:
            json.dump({"t": time.time(), "since": first, "complete": last_exp < time.time() - 3600,
                       "trades": got}, f)
    except OSError as exc:
        log.warning("trade cache %s: %s", path, exc)
    return got


async def variants(args) -> None:
    """Every variant of variant_set on each part of the record, split at --split."""
    data = Path(args.data_dir)
    base = LIVE_2026_12_13.with_(budget_usdc=args.budget) if args.budget else LIVE_2026_12_13
    full = LIVE_2026_12_13.with_(budget_usdc=args.full_budget, max_pos_usdc=args.full_max_pos,
                                 max_underlying_usdc=args.full_max_underlying)
    chosen = variant_set(base, full)
    if args.only:
        names = [n.strip() for n in args.only.split(";") if n.strip()]
        chosen = {n: chosen[n] for n in names if n in chosen}
    bounds = [0.0] + [_since(x) for x in (args.split or "").split(",") if x.strip()] + [float("inf")]
    if args.part:
        k = int(args.part) - 1
        bounds = bounds[k:k + 2]
    probe = base.with_(min_edge_maker=min(0.03, base.min_edge_maker), maker_ticks=1000)
    for lo, hi in zip(bounds, bounds[1:]):
        series, _ = load_record(data, args.step, lo, hi)
        if not series:
            continue
        now = time.time()
        async with aiohttp.ClientSession() as session:
            expired = [s.meta["cid"] for s in series.values() if s.meta["exp"] < now - 3600]
            outcomes = await fetch_outcomes(session, expired, data / "outcomes.json")
            need = sorted({s.meta["cid"] for s in series.values()
                           if any(e.mode == "maker"
                                  for pq, bb, ba in zip(s.pq[::3], s.bb[::3], s.ba[::3])
                                  if bb is not None and ba is not None
                                  for e in sig.entries(pq, sig.Book(bb, ba), s.meta.get("fee") or 0.0, probe))})
            span = {}
            for s in series.values():
                c = s.meta["cid"]
                a, b = span.get(c, (s.t[0], s.meta["exp"]))
                span[c] = (min(a, s.t[0]), max(b, s.meta["exp"]))
            sem = asyncio.Semaphore(4)

            async def one(cid: str) -> tuple[str, list]:
                async with sem:
                    return cid, await cached_trades(session, cid, span[cid][0], span[cid][1],
                                                    data / "trades")
            trades = dict(await asyncio.gather(*(one(c) for c in need)))
        t0 = min(s.t[0] for s in series.values())
        t1 = max(s.t[-1] for s in series.values())
        sims = {}
        for name, (p, kw) in chosen.items():
            sims[name] = simulate(series, outcomes, trades, p, now, **kw)
            log.info("%s: %d trades", name, len(sims[name].trades))
        label = (f"Record {time.strftime('%m-%d %H:%M', time.gmtime(t0))} .. "
                 f"{time.strftime('%m-%d %H:%M', time.gmtime(t1))} UTC: {len(series)} markets, "
                 f"{len(outcomes)} outcomes known, trades of {len(trades)} markets")
        print(variants_text(label, sims, series), flush=True)
        del series, trades, sims


def _since(text: str) -> float:
    """An ISO time, UTC unless it names a zone, as epoch seconds."""
    try:
        d = datetime.fromisoformat(text)
    except ValueError:
        raise SystemExit(f"--since: not an ISO time: {text!r}") from None
    if d.tzinfo is None:
        d = d.replace(tzinfo=timezone.utc)
    return d.timestamp()


def _coins(text: str) -> tuple[str, ...]:
    coins = tuple(c.strip().upper() for c in text.split(",") if c.strip())
    unknown = [c for c in coins if c not in FIT_VENUES]
    if unknown or not coins:
        raise SystemExit(f"--coins: unknown {unknown or text!r}; known {sorted(FIT_VENUES)}")
    return coins


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--data-dir", default="data/options_shadow")
    r.add_argument("--every", type=float, default=60.0, help="seconds between cycles")
    r.add_argument("--max-days", type=float, default=30.0)
    r.add_argument("--min-free-mb", type=float, default=300.0)
    r.add_argument("--coins", default=",".join(DEFAULT_COINS))
    s = sub.add_parser("snapshot")
    s.add_argument("--max-days", type=float, default=30.0)
    s.add_argument("--top", type=int, default=25)
    s.add_argument("--coins", default=",".join(DEFAULT_COINS))
    p = sub.add_parser("report")
    p.add_argument("--data-dir", default="data/options_shadow")
    p.add_argument("--step", type=int, default=300, help="seconds between snapshots kept per market")
    p.add_argument("--no-maker", action="store_true", help="skip the trade download and the maker replay")
    p.add_argument("--max-trade-markets", type=int, default=400)
    p.add_argument("--since", help=f"only the record from this time on (UTC unless zoned), e.g. {E2_FIXED}: "
                                   "E2's test")
    v = sub.add_parser("variants", help="the live rules and their variants, side by side, per part of the record")
    v.add_argument("--data-dir", default="data/options_shadow")
    v.add_argument("--step", type=int, default=300)
    v.add_argument("--split", default="", help="comma-separated ISO times the record is cut at")
    v.add_argument("--part", default="", help="only this part (1 = before the first cut)")
    v.add_argument("--only", default="", help="semicolon-separated variant names")
    v.add_argument("--budget", type=float, default=0.0, help="the base variants' budget (default 20)")
    v.add_argument("--full-budget", type=float, default=47.0)
    v.add_argument("--full-max-pos", type=float, default=15.0)
    v.add_argument("--full-max-underlying", type=float, default=25.0)
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if args.cmd == "run":
        asyncio.run(run(args))
    elif args.cmd == "snapshot":
        asyncio.run(snapshot(args))
    elif args.cmd == "variants":
        asyncio.run(variants(args))
    else:
        asyncio.run(report(args))


if __name__ == "__main__":
    main()
