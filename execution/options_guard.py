"""
execution/options_guard.py
──────────────────────────
OptionsValueGuard — trades the daily BTC/ETH price markets against option-implied
fair values (spec Kralik_otlete.md, E1), in the variant that bids only at the top
of the book.

Where the fair values come from
───────────────────────────────
The read-only shadow service (scripts/options_shadow_study.py run) fits an SVI
smile per expiry from Deribit/OKX/Bybit/Binance chains every minute and writes the
smiles, the markets in scope and the expiries the venues disagree on to
OPTIONS_FEED_PATH. Fitting takes 20-30 s of CPU a cycle, so it stays out of this
process: each poll here re-prices the last smiles at a fresh Binance spot
(Surface.rescaled) and reads the books. A coin whose smiles are older than
OPTIONS_FEED_MAX_AGE_S, or whose spot moved more than OPTIONS_MAX_SPOT_MOVE since
the fit, is not bid on.

The rules (strategy/options_signals.py)
───────────────────────────────────────
  • Maker: a bid only where it would be the best bid alone (best bid + tick) and
    still clears OPTIONS_MIN_EDGE_MAKER after the VRP buffer. Outbid, a fair value
    that moved OPTIONS_REQUOTE_MOVE, a stale feed, venues that disagree, or the
    last OPTIONS_MIN_TIME_TO_END_H: cancelled.
  • Taker: only at the ends of the price range (OPTIONS_TAKER_BAND), with
    OPTIONS_MIN_EDGE_TAKER after the fee.
  • Exits, OPTIONS_EXIT_MODE=taker: into the bid on take-profit, fair value
    reached, expected value negative for OPTIONS_EV_PERSIST_S, and near expiry the
    coin-flip rule. Otherwise held to resolution.
  • Exits, OPTIONS_EXIT_MODE=maker: never into the bid. What is held is offered a
    tick under the best ask while that is OPTIONS_EXIT_EDGE over its value
    (OPTIONS_FAIR_WEIGHT x P_Q, the rest the book's mid); what nobody takes is
    held to resolution.
  • Caps: budget, position, coin and direction, coin and expiry, and with
    OPTIONS_MAX_LEAN_USDC what a 1 % move may cost the whole book: a bet that
    leans the way the book already does is cut to fit, one that leans against it
    has room. Resting bids count as if filled: fills come together when the price
    runs through the bids (2026-12-09: three on one expiry within two hours).
  • Stop: at OPTIONS_MAX_LOSS_USDC (realised plus what is held, at the bid) the
    bids are cancelled and nothing new is opened; exits go on.
  • Day: at the breaker's DAILY_LOSS_LIMIT the same for 24 hours, with
    DAILY_LOSS_ACTION=pause. With halt the whole bot stops, exits included.

Replayed on 2026-12-07..13 this variant made 14 trades, all winners: +6.91 USDC
on 20 USDC with Kelly 0.5. A small sample; Dr. Králik approved going live on
2026-12-13. By 2026-12-30 the record showed why live only broke even: buying had
gained about 16 USDC of value and selling into the bid had given 15 back. Own
offers, the lean cap and four positions an expiry (the owner's decision that day)
made about three times the value of the old exits in the replay of 12-06..30.

Off unless OPTIONS_ARB_ENABLED=true. With OPTIONS_ARB_DRY_RUN=true (the default)
it logs what it would do and sends nothing.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import time
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import TYPE_CHECKING, Awaitable, Callable, Iterable

from core.clob_client import _FILLED_STATUSES, filled_buy, prime_market_meta
from risk.circuit_breaker import CircuitBreakerTripped
from strategy import options_signals as sig
from strategy.options_markets import PriceMarket
from strategy.options_pricer import SVI, Slice, Surface
from strategy.reward_quotes import best_other

if TYPE_CHECKING:
    from core.clob_client import PolyClient
    from risk.circuit_breaker import CircuitBreaker
    from telemetry.telegram import TelegramNotifier

logger = logging.getLogger(__name__)


def _flag(name: str, default: bool) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    return default if not raw else raw in ("1", "true", "yes", "on")


def _num(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except (TypeError, ValueError):
        return float(default)


OPTIONS_ARB_ENABLED: bool = _flag("OPTIONS_ARB_ENABLED", False)
OPTIONS_ARB_DRY_RUN: bool = _flag("OPTIONS_ARB_DRY_RUN", True)
OPTIONS_FEED_PATH: str = os.environ.get(
    "OPTIONS_FEED_PATH", "/home/ubuntu/polybot-dev/options-fv/data/options_shadow/feed.json")
OPTIONS_STATE_PATH: str = os.environ.get("OPTIONS_STATE_PATH", "options_live.json")
OPTIONS_COINS: tuple = tuple(c.strip().upper() for c in os.environ.get("OPTIONS_CURRENCIES", "BTC,ETH").split(",")
                             if c.strip())
OPTIONS_POLL_S: float = _num("OPTIONS_POLL_S", 15.0)
OPTIONS_FEED_MAX_AGE_S: float = _num("OPTIONS_FEED_MAX_AGE_S", 180.0)
OPTIONS_MAX_SPOT_MOVE: float = _num("OPTIONS_MAX_SPOT_MOVE", 0.02)
OPTIONS_MAX_LOSS_USDC: float = _num("OPTIONS_MAX_LOSS_USDC", 6.0)
OPTIONS_EV_PERSIST_S: float = _num("OPTIONS_EV_PERSIST_S", 600.0)
OPTIONS_REENTRY_S: float = _num("OPTIONS_REENTRY_S", 600.0)
OPTIONS_RESOLVE_AFTER_S: float = _num("OPTIONS_RESOLVE_AFTER_S", 600.0)
# The bankroll from the wallet: its free collateral plus what this guard holds at
# cost, less a reserve, never above OPTIONS_BUDGET_USDC. Kelly sizes against it,
# so the stakes grow with a winning wallet and shrink with a losing one.
OPTIONS_BUDGET_FROM_WALLET: bool = _flag("OPTIONS_BUDGET_FROM_WALLET", False)
OPTIONS_CASH_RESERVE_USDC: float = _num("OPTIONS_CASH_RESERVE_USDC", 1.0)
_CASH_TTL_S = 300.0
_CASH_SETTLE_S = 60.0          # after a trade, the wallet is read again once it has settled

_GAMMA_URL = "https://gamma-api.polymarket.com/markets"
_SHARE_EPS = 0.005
# Fills are read this far back, and remembered twice as long so none is applied twice.
_FILL_WINDOW_S = 6 * 3600.0
_LATE_FILL_S = 600.0
_INFO_TTL_S = 600.0
_RETRY_S = 120.0
_ORPHAN_TRIES = 5
# An offer of ours follows the best ask down at once, but up only by this much:
# every move costs its place in the queue. And it comes down only when less than
# half the asked edge is left, so a value that flickers does not move it.
_OFFER_RAISE = 0.005
_OFFER_KEEP = 0.5
# Off the book this long before the market ends: whoever knows the outcome first
# would take a winning share under its dollar. Selling in the last half hour gained
# nothing in the replay of 2026-12-06..30.
_OFFER_END_S = 600.0


# ═══════════════════════════════════════════════════════════════════════════════
# Reads from outside the exchange client
# ═══════════════════════════════════════════════════════════════════════════════

async def fetch_spot(coins: Iterable[str]) -> dict[str, float]:
    """Binance <COIN>USDT mid, the price the markets settle on; {} if unreadable."""
    import httpx  # noqa: PLC0415 — optional at import time

    from core.options_feed import _BINANCE_SPOT, SPOT_SYMBOL  # noqa: PLC0415

    syms = [SPOT_SYMBOL[c] for c in coins if c in SPOT_SYMBOL]
    try:
        async with httpx.AsyncClient(timeout=10.0) as http:
            resp = await http.get(f"{_BINANCE_SPOT}/ticker/bookTicker",
                                  params={"symbols": "[" + ",".join(f'"{s}"' for s in syms) + "]"})
        rows = resp.json() if resp.status_code == 200 else []
    except Exception as exc:  # noqa: BLE001
        logger.warning("OptionsGuard | spot read failed: %s", exc)
        return {}
    back = {v: k for k, v in SPOT_SYMBOL.items()}
    out: dict[str, float] = {}
    for row in rows if isinstance(rows, list) else []:
        try:
            bid, ask = float(row["bidPrice"]), float(row["askPrice"])
        except (KeyError, TypeError, ValueError):
            continue
        coin = back.get(row.get("symbol"))
        if coin and bid > 0.0 and ask > 0.0:
            out[coin] = 0.5 * (bid + ask)
    return out


async def _gamma_rows(params: dict) -> "list | None":
    import httpx  # noqa: PLC0415

    try:
        async with httpx.AsyncClient(timeout=20.0) as http:
            resp = await http.get(_GAMMA_URL, params=params)
        rows = resp.json() if resp.status_code == 200 else None
    except Exception as exc:  # noqa: BLE001
        logger.warning("OptionsGuard | Gamma read failed: %s", exc)
        return None
    return rows if isinstance(rows, list) else None


async def fetch_market_info(condition_id: str) -> "dict | None":
    """Gamma's row for one open market, or None."""
    for row in await _gamma_rows({"condition_ids": condition_id}) or []:
        if str(row.get("conditionId")) == condition_id:
            return row
    return None


async def fetch_outcome(condition_id: str) -> "float | None":
    """What a YES share paid (1, 0, or 0.5 on a split) once Gamma reports it settled; else None."""
    for row in await _gamma_rows({"condition_ids": condition_id, "closed": "true"}) or []:
        if str(row.get("conditionId")) != condition_id:
            continue
        try:
            prices = [float(x) for x in json.loads(row.get("outcomePrices") or "[]")]
        except (TypeError, ValueError):
            return None
        if len(prices) != 2:
            return None
        if max(prices) >= 0.99:
            return 1.0 if prices[0] >= 0.99 else 0.0
        if abs(prices[0] - 0.5) < 0.01 and abs(prices[1] - 0.5) < 0.01:
            return 0.5
    return None


# ═══════════════════════════════════════════════════════════════════════════════
# Pure helpers
# ═══════════════════════════════════════════════════════════════════════════════

def market_from(meta: dict) -> PriceMarket:
    """A market row of the feed (scripts/options_shadow_study.py market_meta) as a PriceMarket."""
    return PriceMarket(
        condition_id=str(meta["cid"]), question=str(meta.get("q") or ""), coin=str(meta["coin"]),
        kind=str(meta["kind"]), lo=meta.get("lo"), hi=meta.get("hi"), expiry_ts=float(meta["exp"]),
        yes_token=str(meta["yes"]), no_token=str(meta["no"]), tick=float(meta.get("tick") or 0.01),
        min_size=float(meta.get("min") or 5.0), fee_rate=float(meta.get("fee") or 0.0),
        neg_risk=bool(meta.get("neg")), event_slug=str(meta.get("slug") or ""))


def surface_from(coin: str, row: dict) -> Surface:
    """A coin's entry of the feed as the Surface it was fitted as."""
    slices = [Slice(float(e), float(f), SVI(*(float(x) for x in p))) for e, f, *p in row["slices"]]
    return Surface(coin, slices, float(row["spot"]), float(row["built"]))


def flags(pm: PriceMarket, surface: Surface, anomalous: "set[float]") -> str:
    """'a' when a slice either side of the market's expiry is anomalous; 'x' when none comes after it."""
    exps = [s.expiry_ts for s in surface.slices]
    after = [e for e in exps if e >= pm.expiry_ts]
    if not after:
        return "x"
    before = [e for e in exps if e <= pm.expiry_ts]
    near = ([before[-1]] if before else []) + [after[0]]
    return "a" if any(e in anomalous for e in near) else ""


def top_book(raw: "dict | None", tick: float) -> "sig.Book | None":
    """Best levels of a book as PolyClient.get_orderbooks returns it."""
    if not raw:
        return None
    try:
        bids = [(float(x["price"]), float(x["size"])) for x in raw.get("bids") or []]
        asks = [(float(x["price"]), float(x["size"])) for x in raw.get("asks") or []]
    except (KeyError, TypeError, ValueError):
        return None
    bid = max((p for p, _ in bids), default=None)
    ask = min((p for p, _ in asks), default=None)
    return sig.Book(bid, ask,
                    sum(s for p, s in bids if bid is not None and p == bid),
                    sum(s for p, s in asks if ask is not None and p == ask), tick)


# ═══════════════════════════════════════════════════════════════════════════════
# State
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass
class Bid:
    """A resting maker BUY of ours."""
    oid:    str
    cid:    str
    side:   str                 # "YES" or "NO"
    token:  str
    price:  float
    shares: float               # still resting
    edge:   float               # per share, at posting
    fair:   float               # the token's fair value (buffer off) at posting
    posted: float
    dirn:   int
    meta:   dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, row: dict) -> "Bid":
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in row.items() if k in known})


@dataclass
class Offer:
    """A resting maker SELL of shares held."""
    oid:    str
    cid:    str
    side:   str                 # the token offered, "YES" or "NO"
    price:  float
    shares: float               # still resting
    rest:   float               # shares held at posting that it does not cover
    posted: float

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class Position:
    """Shares held in one market."""
    cid:     str
    title:   str
    coin:    str
    side:    str
    token:   str
    shares:  float
    cost:    float              # USDC paid for the shares still held, fees included
    edge:    float              # per share, at entry
    opened:  float
    expiry:  float
    dirn:    int
    mode:    str                # "maker" or "taker"
    meta:    dict = field(default_factory=dict)
    realised: float = 0.0       # from part-sales
    ev_neg_since: float = 0.0

    @property
    def avg_cost(self) -> float:
        return self.cost / self.shares if self.shares > _SHARE_EPS else 0.0

    def as_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, row: dict) -> "Position":
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in row.items() if k in known})


# ═══════════════════════════════════════════════════════════════════════════════
# The guard
# ═══════════════════════════════════════════════════════════════════════════════

class OptionsValueGuard:
    """Bids at the top of the book where option fair value says a token is cheap; sells into the bid on the
    E1 rules, or only through its own offers (OPTIONS_EXIT_MODE)."""

    def __init__(
        self,
        client:   "PolyClient",
        breaker:  "CircuitBreaker",
        notifier: "TelegramNotifier",
        *,
        fee_engine=None,
        enabled:  "bool | None" = None,
        dry_run:  "bool | None" = None,
        params:   "sig.Params | None" = None,
        feed_path: "str | None" = None,
        state_path: "str | None" = None,
        coins:    "Iterable[str] | None" = None,
        max_loss: "float | None" = None,
        budget_from_wallet: "bool | None" = None,
        exclude_titles: "Callable[[], set[str]] | None" = None,
        fetch_spot: "Callable[[Iterable[str]], Awaitable[dict[str, float]]]" = fetch_spot,
        fetch_info: "Callable[[str], Awaitable[dict | None]]" = fetch_market_info,
        fetch_outcome: "Callable[[str], Awaitable[float | None]]" = fetch_outcome,
    ) -> None:
        self._client = client
        self._breaker = breaker
        self._notifier = notifier
        self._fee_engine = fee_engine
        self._enabled = OPTIONS_ARB_ENABLED if enabled is None else enabled
        self._dry_run = OPTIONS_ARB_DRY_RUN if dry_run is None else dry_run
        self._p = params or sig.Params.from_env()
        self._feed_path = Path(feed_path or OPTIONS_FEED_PATH)
        self._path = Path(state_path or OPTIONS_STATE_PATH)
        self._coins = tuple(coins or OPTIONS_COINS)
        self._max_loss = OPTIONS_MAX_LOSS_USDC if max_loss is None else max_loss
        self._from_wallet = OPTIONS_BUDGET_FROM_WALLET if budget_from_wallet is None else budget_from_wallet
        self._cash: "float | None" = None           # the wallet's collateral, last read
        self._cash_at = 0.0
        self._cash_held = 0.0                       # the shares held at cost when it was read
        self._exclude = exclude_titles
        self._fetch_spot = fetch_spot
        self._fetch_info = fetch_info
        self._fetch_outcome = fetch_outcome
        self._poll = max(5.0, OPTIONS_POLL_S)

        self._positions: dict[str, Position] = {}
        self._bids: dict[str, Bid] = {}
        self._offers: dict[str, Offer] = {}
        # order id → what it was for: every order of ours, resting or recently
        # cancelled, so a fill that lands after a cancel is still attributed.
        self._orders: dict[str, dict] = {}
        self._applied: dict[str, float] = {}
        self._realised = 0.0
        self._closed: list[dict] = []
        self._stopped = ""
        self._started_ts: "float | None" = None
        # Nothing below is kept across restarts.
        self._orphans: dict[str, int] = {}          # order id → cancel attempts
        self._feed: "dict | None" = None
        self._feed_mtime = 0.0
        self._info: dict[str, tuple[float, "dict | None"]] = {}
        self._ticks: dict[str, float] = {}
        self._cooldown: dict[str, float] = {}
        self._marks: dict[str, float] = {}          # cid → the bid for the side held
        self._next_resolve: dict[str, float] = {}
        self._fresh: tuple = ()
        self._leans: dict[str, float] = {}          # cid → what a YES share gains on +1 %, last known
        self._offer_wait: dict[str, float] = {}     # cid → no new offer before
        self._moved_at = 0.0                        # shares last bought, sold or settled
        self._fills_read = time.time()              # fills are known up to here
        logger.info(
            "OptionsGuard init | %s | budget %s, Kelly %.2f, position %.2f, coin+direction %.2f, "
            "%d per coin+expiry, lean %s | maker edge %.3f at +%d tick(s), taker %.3f within %.2f | exits: %s "
            "| stop at -%.2f | feed %s",
            "TRADING" if self._enabled and not self._dry_run else "DRY RUN" if self._enabled else "off",
            (f"the wallet up to {self._p.budget_usdc:.2f} USDC, {OPTIONS_CASH_RESERVE_USDC:.2f} kept"
             if self._from_wallet else f"{self._p.budget_usdc:.2f} USDC"),
            self._p.kelly_fraction, self._p.max_pos_usdc, self._p.max_underlying_usdc,
            self._p.max_per_expiry,
            f"{self._p.max_lean_usdc:.2f} per 1%" if self._p.max_lean_usdc > 0.0 else "uncapped",
            self._p.min_edge_maker, self._p.maker_ticks, self._p.min_edge_taker, self._p.taker_band,
            (f"own offers {self._p.exit_edge:.3f} over value ({self._p.fair_weight:.2f} x P_Q), else held"
             if self._p.exit_mode == "maker" else
             f"take-profit {self._p.exit_capture:.2f}, last {self._p.min_time_to_end_h:.0f} h: {self._p.end_mode}"),
            self._max_loss, self._feed_path,
        )

    # ── state ─────────────────────────────────────────────────────────────────

    def restore(self) -> int:
        """Load what a previous process left. Returns the number of positions held."""
        try:
            raw = json.loads(self._path.read_text())
        except FileNotFoundError:
            return 0
        except (OSError, ValueError) as exc:
            logger.error("OptionsGuard | %s is unreadable (%s): starting empty", self._path, exc)
            return 0
        for row in raw.get("positions") or []:
            p = Position.from_dict(row)
            self._positions[p.cid] = p
        # Orders the previous process left are cancelled on the first poll: nothing
        # follows the book for them. Their ids stay known, so fills are still applied.
        for row in (raw.get("bids") or []) + (raw.get("offers") or []):
            self._orphans[str(row.get("oid"))] = 0
        self._fills_read = float(raw.get("fills_read") or raw.get("saved_at") or self._fills_read)
        self._leans = {str(k): float(v) for k, v in (raw.get("leans") or {}).items()}
        self._orders = dict(raw.get("orders") or {})
        for row in self._orders.values():
            row.setdefault("retired", time.time())
        self._applied = dict(raw.get("applied") or {})
        self._realised = float(raw.get("realised") or 0.0)
        self._closed = list(raw.get("closed") or [])
        self._stopped = str(raw.get("stopped") or "")
        self._started_ts = raw.get("started_ts")
        if self._positions or self._orphans:
            logger.info("OptionsGuard | restored %d position(s) (cost %.4f USDC), %d order(s) to cancel%s",
                        len(self._positions), sum(p.cost for p in self._positions.values()),
                        len(self._orphans), f" | stopped: {self._stopped}" if self._stopped else "")
        return len(self._positions)

    def _save(self) -> None:
        body = {
            "version": 1, "saved_at": time.time(), "started_ts": self._started_ts,
            "stopped": self._stopped, "realised": self._realised,
            "positions": [p.as_dict() for p in self._positions.values()],
            "bids": [b.as_dict() for b in self._bids.values()],
            "offers": [o.as_dict() for o in self._offers.values()],
            "leans": self._leans, "fills_read": self._fills_read,
            "orders": self._orders, "applied": self._applied, "closed": self._closed[-200:],
        }
        try:
            tmp = self._path.with_suffix(self._path.suffix + ".tmp")
            tmp.write_text(json.dumps(body))
            tmp.replace(self._path)
        except OSError as exc:
            logger.warning("OptionsGuard | cannot write %s: %s", self._path, exc)

    # ── what the rest of the bot asks ─────────────────────────────────────────

    def managed_titles(self) -> set[str]:
        """Titles whose inventory this owns, for WalletReconciler."""
        return ({p.title for p in self._positions.values() if p.title}
                | {str(b.meta.get("q")) for b in self._bids.values() if b.meta.get("q")})

    def committed(self) -> float:
        """Collateral in use: the shares held at cost, and the resting bids."""
        return (sum(p.cost for p in self._positions.values())
                + sum(b.price * b.shares for b in self._bids.values()))

    def bankroll(self) -> float:
        """
        What Kelly sizes against and the budget cap allows. From the wallet: its
        collateral (resting bids are still in it) plus the shares this guard held
        at cost at that reading, less the reserve, capped by OPTIONS_BUDGET_USDC;
        0 until the wallet was read. Both halves come from one moment, so a fill
        the chain has not settled yet is never counted twice.
        """
        if not self._from_wallet:
            return self._p.budget_usdc
        if self._cash is None:
            return 0.0
        return max(0.0, min(self._p.budget_usdc, self._cash + self._cash_held - OPTIONS_CASH_RESERVE_USDC))

    async def _read_cash(self, now: float) -> None:
        if not self._from_wallet or (self._cash is not None and now - self._cash_at < _CASH_TTL_S):
            return
        read = getattr(self._client, "collateral_balance", None)
        try:
            cash = await read() if callable(read) else None
        except Exception as exc:  # noqa: BLE001 — the last reading stands
            logger.warning("OptionsGuard | wallet read failed: %s", exc)
            return
        if cash is not None:
            self._cash, self._cash_at = float(cash), now
            self._cash_held = sum(p.cost for p in self._positions.values())

    def _wallet_moved(self, now: float) -> None:
        """Shares were bought, sold or settled: the wallet is read again once that has settled."""
        self._cash_at = min(self._cash_at, now - _CASH_TTL_S + _CASH_SETTLE_S)
        self._moved_at = now

    def result(self) -> float:
        """Realised result plus the shares held, marked at the bid (at cost when no bid was read)."""
        held = sum(p.shares * self._marks[p.cid] - p.cost if p.cid in self._marks else 0.0
                   for p in self._positions.values())
        return self._realised + held

    def summary(self) -> str:
        if not self._enabled and not self._positions:
            return "off"
        paused = self._breaker.paused_until()
        state = (f"stopped ({self._stopped})" if self._stopped
                 else f"not buying until {paused:%m-%d %H:%M} UTC (daily loss limit)" if paused
                 else "dry run" if self._dry_run else "trading" if self._enabled else "off")
        age = time.time() - float(self._feed.get("t") or 0.0) if self._feed else None
        own = f", {len(self._offers)} offer(s)" if self._p.exit_mode == "maker" else ""
        if self._p.max_lean_usdc > 0.0:
            own += f", lean {self.lean():+.2f} of {self._p.max_lean_usdc:.2f} per 1%"
        return (f"{state} | feed {'none' if age is None else f'{age:.0f}s old'}, fresh {','.join(self._fresh) or 'none'}"
                f" | {len(self._positions)} position(s), {len(self._bids)} bid(s){own} | in use "
                f"{self.committed():.2f} of {self.bankroll():.2f} USDC | result {self.result():+.4f} "
                f"(realised {self._realised:+.4f})")

    # ── loop ──────────────────────────────────────────────────────────────────

    async def run(self) -> None:
        logger.info("OptionsGuard started | poll=%.0fs", self._poll)
        try:
            while True:
                try:
                    await self.poll_once()
                except (CircuitBreakerTripped, asyncio.CancelledError):
                    raise
                except Exception as exc:  # noqa: BLE001
                    logger.error("OptionsGuard poll failed: %s", exc, exc_info=True)
                await asyncio.sleep(self._poll)
        except asyncio.CancelledError:
            logger.info("OptionsGuard stopped")
            raise

    async def poll_once(self, now: "float | None" = None) -> None:
        now = time.time() if now is None else now
        await self._cancel_orphans()
        if not self._enabled:
            return
        if self._started_ts is None:
            self._started_ts = now
        try:
            feed = self._load_feed()
            spot = await self._fetch_spot(self._coins) if feed else {}
            surfaces = self._surfaces(feed, spot, now)
            self._fresh = tuple(sorted(surfaces))
            markets = self._markets(feed, now)
            await self._apply_fills(now)
            await self._resolve(now)
            tokens = {m["yes"] for m in markets.values()}
            tokens |= {str(p.meta.get("yes")) for p in self._positions.values() if p.meta.get("yes")}
            tokens |= {str(b.meta.get("yes")) for b in self._bids.values() if b.meta.get("yes")}
            books: dict = {}
            if tokens and surfaces:
                try:
                    books = await self._client.get_orderbooks(sorted(tokens))
                except Exception as exc:  # noqa: BLE001 — no books: the bids come down, nothing opens
                    logger.warning("OptionsGuard | book read failed: %s", exc)
            self._note_leans(now, surfaces)
            if self._p.exit_mode == "maker":
                await self._keep_offers(now, surfaces, books)
            else:
                await self._exits(now, surfaces, books)
            touched = await self._keep_bids(now, surfaces, books)
            if not self._stopped and self._breaker.paused_until() is None:
                await self._read_cash(now)
                await self._enter(now, markets, surfaces, books, touched)
            await self._check_stop(now)
        finally:
            self._save()

    async def _cancel_orphans(self) -> None:
        for oid, tries in list(self._orphans.items()):
            try:
                await self._client.cancel_order(oid)
                logger.warning("OptionsGuard | cancelled an order left resting: %s", oid[:14])
                del self._orphans[oid]
            except Exception as exc:  # noqa: BLE001
                self._orphans[oid] = tries + 1
                logger.warning("OptionsGuard | could not cancel %s (try %d): %s", oid[:14], tries + 1, exc)
                if tries + 1 >= _ORPHAN_TRIES:
                    del self._orphans[oid]

    # ── fair values ───────────────────────────────────────────────────────────

    def _load_feed(self) -> "dict | None":
        try:
            mtime = os.stat(self._feed_path).st_mtime
        except OSError:
            return self._feed
        if mtime != self._feed_mtime:
            try:
                self._feed = json.loads(self._feed_path.read_text())
                self._feed_mtime = mtime
            except (OSError, ValueError) as exc:
                logger.warning("OptionsGuard | feed unreadable: %s", exc)
        return self._feed

    def _surfaces(self, feed: "dict | None", spot: dict, now: float) -> "dict[str, tuple[Surface, set]]":
        """coin → (smiles re-priced at the current spot, anomalous expiries), for coins fresh enough to bid on."""
        out: dict[str, tuple[Surface, set]] = {}
        for coin, row in ((feed or {}).get("coins") or {}).items():
            if coin not in self._coins or coin not in spot:
                continue
            try:
                surf = surface_from(coin, row)
            except (KeyError, TypeError, ValueError):
                continue
            if now - surf.built_ts > OPTIONS_FEED_MAX_AGE_S or not surf.slices or surf.spot <= 0.0:
                continue
            if abs(spot[coin] / surf.spot - 1.0) > OPTIONS_MAX_SPOT_MOVE:
                logger.warning("OptionsGuard | %s moved %.2f%% since its smiles were fitted: not bid on",
                               coin, 100.0 * (spot[coin] / surf.spot - 1.0))
                continue
            out[coin] = (surf.rescaled(spot[coin], now), {float(e) for e in row.get("anom") or []})
        return out

    def _markets(self, feed: "dict | None", now: float) -> dict[str, dict]:
        return {str(m["cid"]): m for m in (feed or {}).get("markets") or []
                if m.get("coin") in self._coins and float(m.get("exp") or 0.0) > now}

    def _tick(self, pm: PriceMarket) -> float:
        return self._ticks.get(pm.condition_id, pm.tick)

    def _price(self, pm: PriceMarket, surfaces: dict, books: dict) -> "tuple[float, sig.Book, Surface, set] | None":
        got = surfaces.get(pm.coin)
        if got is None:
            return None
        surf, anom = got
        yes = top_book(books.get(pm.yes_token), self._tick(pm))
        pq = pm.fair(surf)
        if yes is None or pq is None:
            return None
        return pq, yes, surf, anom

    async def _ready(self, pm: PriceMarket, now: float) -> bool:
        """Whether the market takes orders; primes its tick and neg-risk flag for signing."""
        cached = self._info.get(pm.condition_id)
        if cached is None or now - cached[0] > _INFO_TTL_S:
            cached = (now, await self._fetch_info(pm.condition_id))
            self._info[pm.condition_id] = cached
        info = cached[1]
        if not info or info.get("closed") or not info.get("acceptingOrders", True) \
                or not info.get("enableOrderBook", True):
            return False
        prime_market_meta(info)
        try:
            self._ticks[pm.condition_id] = float(info.get("orderPriceMinTickSize") or pm.tick)
        except (TypeError, ValueError):
            pass
        return True

    # ── caps ──────────────────────────────────────────────────────────────────

    def _note_leans(self, now: float, surfaces: dict) -> None:
        """The lean of what is held and bid for, at the current spot; the last known where a coin has no fresh smiles."""
        metas = {p.cid: p.meta for p in self._positions.values()} | {b.cid: b.meta for b in self._bids.values()}
        for cid, meta in metas.items():
            self._lean_of(market_from(meta), surfaces, now)
        for cid in [c for c in self._leans if c not in metas]:
            del self._leans[cid]

    def _lean_of(self, pm: PriceMarket, surfaces: dict, now: float) -> float:
        """USDC one YES share of this market gains when the coins rise 1 %; nothing once it has ended."""
        if now >= pm.expiry_ts:
            self._leans[pm.condition_id] = 0.0
            return 0.0
        got = surfaces.get(pm.coin)
        fwd, iv = (got[0].forward(pm.expiry_ts), got[0].atm_iv(pm.expiry_ts)) if got else (None, None)
        if fwd and iv:
            self._leans[pm.condition_id] = sig.lean_per_share(pm.coin, pm.lo, pm.hi, fwd, iv,
                                                              (pm.expiry_ts - now) / 3600.0)
        return self._leans.get(pm.condition_id, 0.0)

    def lean(self) -> float:
        """USDC the book, resting bids counted as filled, gains when the coins rise 1 % (and loses when they fall)."""
        return sum(self._leans.get(x.cid, 0.0) * x.shares * (1.0 if x.side == "YES" else -1.0)
                   for x in (*self._positions.values(), *self._bids.values()))

    def _exposures(self) -> list[sig.Exposure]:
        held = [sig.Exposure(p.coin, p.dirn, p.expiry, p.cost) for p in self._positions.values()]
        bids = [sig.Exposure(str(b.meta.get("coin")), b.dirn, float(b.meta.get("exp") or 0.0), b.price * b.shares)
                for b in self._bids.values()]
        return held + bids

    # ── fills ─────────────────────────────────────────────────────────────────

    async def _apply_fills(self, now: float) -> None:
        # Bids resting, or cancelled lately: a fill can land just after a cancel.
        live = [r for r in self._orders.values()
                if not r.get("retired") or now - float(r["retired"]) < _LATE_FILL_S]
        if not live:
            return
        # Further back when the feed, or this process, was silent for longer: an
        # offer can rest for days.
        since = max(min(now - _FILL_WINDOW_S, self._fills_read - _LATE_FILL_S),
                    min(float(r.get("posted") or now) for r in live) - 120.0)
        fills = await self._client.fills_since(since)
        if fills is None:
            return
        self._fills_read = now
        for f in sorted(fills, key=lambda f: f.get("ts") or 0.0):
            oid = str(f.get("order") or "").lower()
            row = self._orders.get(oid)
            key = f"{f.get('trade')}:{oid}"
            if row is None or key in self._applied:
                continue
            self._applied[key] = now
            try:
                shares, price = float(f["shares"]), float(f["price"])
            except (KeyError, TypeError, ValueError):
                continue
            await self._filled(oid, row, shares, price, now)
        for key in [k for k, at in self._applied.items() if now - at > 2 * _FILL_WINDOW_S]:
            del self._applied[key]
        for oid in [o for o, r in self._orders.items()
                    if r.get("retired") and now - float(r["retired"]) > 2 * _FILL_WINDOW_S]:
            del self._orders[oid]

    async def _filled(self, oid: str, row: dict, shares: float, price: float, now: float) -> None:
        if row.get("action") == "SELL":
            await self._offer_filled(oid, row, shares, price, now)
            return
        cid, meta = row["cid"], row.get("meta") or {}
        p = self._positions.get(cid)
        if p is None:
            p = Position(cid=cid, title=str(meta.get("q") or ""), coin=str(meta.get("coin")), side=row["side"],
                         token=row["token"], shares=0.0, cost=0.0, edge=float(row.get("edge") or 0.0),
                         opened=now, expiry=float(meta.get("exp") or 0.0), dirn=int(row.get("dir") or 0),
                         mode="maker", meta=meta)
            self._positions[cid] = p
        p.shares += shares
        p.cost += shares * price                    # a maker pays no fee
        b = self._bids.get(cid)
        if b is not None and b.oid == oid:
            b.shares -= shares
            if b.shares < _SHARE_EPS:
                del self._bids[cid]
                self._orders[oid]["retired"] = now
        self._wallet_moved(now)
        logger.info("OptionsGuard | bid filled: bought %.2f %s @ %.3f | %s", shares, row["side"], price,
                    p.title[:60])
        await self._say(f"📈 OPTIONS — bought {shares:.2f} {row['side']} @ {price:.3f} (maker)\n  {p.title[:64]}")
        self._save()

    # ── exits ─────────────────────────────────────────────────────────────────

    async def _exits(self, now: float, surfaces: dict, books: dict) -> None:
        for cid, p in list(self._positions.items()):
            if now >= p.expiry:
                continue                            # settles: _resolve
            pm = market_from(p.meta)
            got = self._price(pm, surfaces, books)
            if got is None:
                continue                            # no fresh fair value: hold
            pq, yes, _, _ = got
            p_win = pq if p.side == "YES" else 1.0 - pq
            bid = yes.bid if p.side == "YES" else (None if yes.ask is None else round(1.0 - yes.ask, 6))
            if bid is not None:
                self._marks[cid] = bid
            call = sig.exit_decision(p.avg_cost, p.edge, p_win, bid, pm.fee_rate,
                                     (p.expiry - now) / 3600.0, self._p)
            if call.exit and call.reason == "ev-negative":
                if not p.ev_neg_since:
                    p.ev_neg_since = now
                if now - p.ev_neg_since < OPTIONS_EV_PERSIST_S:
                    continue
            elif not call.exit:
                p.ev_neg_since = 0.0
                continue
            b = self._bids.get(cid)
            if b is not None and not await self._cancel(b, "exiting", now):
                continue
            await self._sell(p, pm, float(bid), call.reason, now)

    async def _sell(self, p: Position, pm: PriceMarket, bid: float, why: str, now: float) -> None:
        if not await self._ready(pm, now):
            return
        if self._dry_run:
            logger.info("OptionsGuard | would sell %.2f %s @ >= %.3f (%s) | %s", p.shares, p.side, bid, why,
                        p.title[:56])
            return
        try:
            resp = await self._client.unwind_leg(p.token, p.shares, price=bid)
        except Exception as exc:  # noqa: BLE001
            logger.warning("OptionsGuard | sell failed on %s: %s", p.title[:48], exc)
            return
        if str((resp or {}).get("status", "")).strip().lower() not in _FILLED_STATUSES:
            logger.info("OptionsGuard | sell not filled on %s (%s): %s", p.title[:48], why, resp)
            return
        proceeds = float(resp.get("taking_amount") or 0.0)
        made = resp.get("making_amount")
        sold = min(p.shares, p.shares if made in (None, "") else float(made))
        if sold <= 0.0:
            return
        fee = sold * sig.taker_fee(proceeds / sold, pm.fee_rate) if proceeds > 0.0 else 0.0
        basis = sold * p.avg_cost
        realised = round(proceeds - fee - basis, 6)
        p.cost -= basis
        p.shares -= sold
        p.realised += realised
        self._wallet_moved(now)
        logger.info("OptionsGuard | sold %.2f %s for %.4f (fee %.4f), %+.4f USDC — %s | %s",
                    sold, p.side, proceeds, fee, realised, why, p.title[:56])
        await self._say(f"📉 OPTIONS — sold {sold:.2f} {p.side} @ {proceeds / sold:.3f}, {realised:+.4f} USDC "
                        f"({why})\n  {p.title[:64]}")
        if p.shares < 0.01:
            self._close(p, now, why)
        self._book(realised)

    # ── exits through our own offers ──────────────────────────────────────────

    def _book_of(self, p: Position, pm: PriceMarket, books: dict) -> sig.Book:
        """The book of the token held, without our own offer. NO's offers are the YES book's bids, mirrored."""
        raw, o = books.get(pm.yes_token), self._offers.get(p.cid)
        size = o.shares if o else 0.0
        if p.side == "YES":
            ask = best_other(raw, "asks", o.price if o else None, size, min_level=1.0)
            bid = best_other(raw, "bids")
        else:
            ask = best_other(raw, "bids", round(1.0 - o.price, 6) if o else None, size, min_level=1.0)
            bid = best_other(raw, "asks")
            ask, bid = (None if x is None else (round(1.0 - x[0], 6), x[1]) for x in (ask, bid))
        return sig.Book(bid[0] if bid else None, ask[0] if ask else None, tick=self._tick(pm))

    async def _keep_offers(self, now: float, surfaces: dict, books: dict) -> None:
        """
        Every position is offered alone at the best ask while that is worth more
        than holding it (sig.exit_ask), and only then. Nothing is sold into the bid.
        """
        for cid, p in list(self._positions.items()):
            o, ending = self._offers.get(cid), now >= p.expiry - _OFFER_END_S
            if ending and o is not None:
                await self._cancel_offer(o, "the market is ending", now)
            if now >= p.expiry:
                continue                            # settles: _resolve
            pm = market_from(p.meta)
            got = self._price(pm, surfaces, books)
            book = self._book_of(p, pm, books)
            if book.bid is not None:
                self._marks[cid] = book.bid
            if ending:
                continue
            value = None
            if got is not None and not flags(pm, got[2], got[3]):
                value = sig.token_value(got[0] if p.side == "YES" else 1.0 - got[0], book, self._p.fair_weight)
            if o is not None:
                why = self._misplaced(o, p, value, book)
                if not why or not await self._cancel_offer(o, why, now):
                    continue
            want = None if value is None else sig.exit_ask(value, book, self._p.exit_edge)
            if want is not None:
                await self._offer(p, pm, want, value, now)

    def _misplaced(self, o: Offer, p: Position, value: "float | None", book: sig.Book) -> str:
        """Why an offer should not rest where it does; empty when it should."""
        if value is None:
            return "no fresh value"
        keep = _OFFER_KEEP * self._p.exit_edge
        if o.price < value + keep - 1e-9:
            return "worth more held"
        if o.shares < self._p.min_shares:
            return ""                               # too few to be posted again: they stay where they are
        top = sig.exit_ask(value, book, keep)
        if top is None:
            return "undercut, worth more held"
        if top < o.price - 1e-9:
            return "undercut"
        if top > o.price + _OFFER_RAISE - 1e-9:
            return "room above"
        return "more to sell" if p.shares - o.shares > o.rest + 1.0 else ""

    async def _offer(self, p: Position, pm: PriceMarket, price: float, value: float, now: float) -> None:
        shares = math.floor(p.shares * 100.0 + 1e-6) / 100.0
        if shares < self._p.min_shares or now < self._offer_wait.get(p.cid, 0.0):
            return                                  # too few for an order: held
        tick = self._tick(pm)
        if not await self._ready(pm, now):
            self._offer_wait[p.cid] = now + _RETRY_S
            return
        if abs(self._tick(pm) - tick) > 1e-12:
            return                                  # priced on a stale tick: again next poll
        if self._dry_run:
            logger.info("OptionsGuard | would offer %.2f %s @ %.3f (value %.3f) | %s", shares, p.side, price,
                        value, p.title[:56])
            self._offer_wait[p.cid] = now + _RETRY_S
            return
        read = getattr(self._client, "share_balance", None)
        held = await read(p.token) if callable(read) else None
        if held is not None and held + _SHARE_EPS < shares:
            if now - self._moved_at < 2.0 * _CASH_SETTLE_S:
                return                              # a purchase reaches the chain some seconds after it matched
            shares = math.floor(held * 100.0 + 1e-6) / 100.0
            if shares < self._p.min_shares:
                return
        try:
            resp = await self._client.post_maker_order(token_id=p.token, side="SELL", desired_price=price,
                                                       size=shares)
        except Exception as exc:  # noqa: BLE001
            logger.warning("OptionsGuard | offer failed on %s: %s", p.title[:48], exc)
            self._offer_wait[p.cid] = now + _RETRY_S
            return
        oid = str((resp or {}).get("order_id") or (resp or {}).get("orderID") or "").lower()
        if not oid:
            logger.warning("OptionsGuard | offer refused on %s: %s", p.title[:48], resp)
            self._offer_wait[p.cid] = now + _RETRY_S
            return
        placed = float((resp or {}).get("price") or price)
        self._offers[p.cid] = Offer(oid=oid, cid=p.cid, side=p.side, price=placed, shares=shares,
                                    rest=p.shares - shares, posted=now)
        self._orders[oid] = {"cid": p.cid, "side": p.side, "token": p.token, "price": placed, "action": "SELL",
                             "posted": now}
        logger.info("OptionsGuard | offer %.2f %s @ %.3f resting (value %.3f, paid %.3f) | %s", shares, p.side,
                    placed, value, p.avg_cost, p.title[:56])
        self._save()

    def _drop_offer(self, cid: str, now: float) -> None:
        o = self._offers.pop(cid, None)
        if o is not None and o.oid in self._orders:
            self._orders[o.oid]["retired"] = now

    async def _cancel_offer(self, o: Offer, why: str, now: float) -> bool:
        """Whether the shares are free to be offered again. False too when it was matched first: the fill is read next poll."""
        try:
            resp = await self._client.cancel_order(o.oid)
        except Exception as exc:  # noqa: BLE001
            logger.warning("OptionsGuard | could not cancel the offer %s: %s", o.oid[:14], exc)
            return False
        self._drop_offer(o.cid, now)
        logger.info("OptionsGuard | offer cancelled (%s): %.2f %s @ %.3f", why, o.shares, o.side, o.price)
        return o.oid in {str(x).lower() for x in (resp or {}).get("canceled") or []}

    async def _offer_filled(self, oid: str, row: dict, shares: float, price: float, now: float) -> None:
        cid = row["cid"]
        o, p = self._offers.get(cid), self._positions.get(cid)
        if o is not None and o.oid == oid:
            o.shares -= shares
            if o.shares < _SHARE_EPS:
                self._drop_offer(cid, now)
        if p is None:
            logger.warning("OptionsGuard | %.2f %s sold @ %.3f, but no position is on the books (%s)", shares,
                           row.get("side"), price, cid[:14])
            return
        sold = min(shares, p.shares)
        basis = sold * p.avg_cost
        realised = round(sold * price - basis, 6)   # a maker pays no fee
        p.cost -= basis
        p.shares -= sold
        p.realised += realised
        self._wallet_moved(now)
        logger.info("OptionsGuard | offer filled: sold %.2f %s @ %.3f, %+.4f USDC | %s", sold, p.side, price,
                    realised, p.title[:56])
        await self._say(f"📉 OPTIONS — sold {sold:.2f} {p.side} @ {price:.3f}, {realised:+.4f} USDC "
                        f"(our offer)\n  {p.title[:64]}")
        if p.shares < 0.01:
            self._close(p, now, "own offer")
        self._book(realised)

    async def _resolve(self, now: float) -> None:
        for cid, p in list(self._positions.items()):
            if now < p.expiry + OPTIONS_RESOLVE_AFTER_S or now < self._next_resolve.get(cid, 0.0):
                continue
            self._next_resolve[cid] = now + 600.0
            y = await self._fetch_outcome(cid)
            if y is None:
                continue
            pay = y if p.side == "YES" else 1.0 - y
            realised = round(p.shares * pay - p.cost, 6)
            p.realised += realised
            self._wallet_moved(now)
            logger.info("OptionsGuard | settled %.2f %s at %.2f: %+.4f USDC | %s", p.shares, p.side, pay,
                        realised, p.title[:56])
            await self._say(f"🏁 OPTIONS — settled {p.shares:.2f} {p.side} at {pay:.2f}, {realised:+.4f} USDC\n"
                            f"  {p.title[:64]}")
            self._close(p, now, "resolution")
            self._book(realised)

    def _close(self, p: Position, now: float, why: str) -> None:
        self._closed.append({"title": p.title, "side": p.side, "mode": p.mode, "opened": p.opened,
                             "closed": now, "realised": p.realised, "why": why})
        self._positions.pop(p.cid, None)
        self._drop_offer(p.cid, now)
        self._marks.pop(p.cid, None)
        self._cooldown[p.cid] = now + OPTIONS_REENTRY_S

    def _book(self, realised: float) -> None:
        self._realised += realised
        self._save()
        self._breaker.book_pnl(round(realised, 6))      # at the day's limit: raises, or pauses the buying

    # ── bids ──────────────────────────────────────────────────────────────────

    async def _keep_bids(self, now: float, surfaces: dict, books: dict) -> set[str]:
        """Cancel the bids that should not rest any more. Returns their markets."""
        touched: set[str] = set()
        paused = self._breaker.paused_until() is not None
        for cid, b in list(self._bids.items()):
            pm = market_from(b.meta)
            got = self._price(pm, surfaces, books)
            why = ""
            if self._stopped:
                why = "stopped"
            elif paused:
                why = "daily loss limit"
            elif got is None:
                why = "no fresh fair value or book"
            elif (pm.expiry_ts - now) / 3600.0 < self._p.min_time_to_end_h:
                why = "too close to the end"
            elif flags(pm, got[2], got[3]):
                why = "venues disagree"
            else:
                pq, yes, _, _ = got
                p_win = pq if b.side == "YES" else 1.0 - pq
                fair_now = p_win - sig.vrp_buffer(p_win, self._p)
                own = yes if b.side == "YES" else yes.mirrored()
                if own.bid is not None and own.bid > b.price + 1e-9:
                    why = "outbid"
                elif sig.needs_requote(b.fair, fair_now, b.price, own, self._p):
                    why = "fair value moved"
            if why and await self._cancel(b, why, now):
                touched.add(cid)
        return touched

    async def _cancel(self, b: Bid, why: str, now: "float | None" = None) -> bool:
        if not self._dry_run:
            try:
                await self._client.cancel_order(b.oid)
            except Exception as exc:  # noqa: BLE001
                logger.warning("OptionsGuard | cancel failed on %s: %s", str(b.meta.get("q"))[:40], exc)
                return False
        if b.oid in self._orders:
            self._orders[b.oid]["retired"] = time.time() if now is None else now
        self._bids.pop(b.cid, None)
        logger.info("OptionsGuard | bid cancelled (%s): %.2f %s @ %.3f | %s", why, b.shares, b.side, b.price,
                    str(b.meta.get("q"))[:56])
        return True

    # ── entries ───────────────────────────────────────────────────────────────

    async def _enter(self, now: float, markets: dict, surfaces: dict, books: dict, skip: set) -> None:
        excluded = self._exclude() if self._exclude else set()
        bank = self.bankroll()
        params = self._p.with_(budget_usdc=bank)
        if bank <= 0.0:
            return
        for cid, meta in markets.items():
            if cid in self._positions or cid in self._bids or cid in skip or now < self._cooldown.get(cid, 0.0):
                continue
            pm = market_from(meta)
            if pm.question in excluded or (pm.expiry_ts - now) / 3600.0 < self._p.min_time_to_end_h:
                continue
            got = self._price(pm, surfaces, books)
            if got is None:
                continue
            pq, yes, surf, anom = got
            if yes.bid is None or yes.ask is None or flags(pm, surf, anom):
                continue
            for e in sig.entries(pq, yes, pm.fee_rate, self._p):
                if e.mode == "maker" and not sig.at_top(e, yes):
                    continue
                fwd = surf.forward(pm.expiry_ts) or 0.5 * ((pm.lo or 0.0) + (pm.hi or 0.0))
                dirn = sig.direction(pm.kind, e.side, pm.lo, pm.hi, fwd)
                room = sig.room_usdc(self._exposures(), pm.coin, dirn, pm.expiry_ts, params)
                shares = sig.size_shares(e, bank, params, room)
                if self._p.max_lean_usdc > 0.0 and shares > 0.0:
                    each = self._lean_of(pm, surfaces, now) * (1.0 if e.side == "YES" else -1.0)
                    shares = min(shares, sig.lean_room_shares(self.lean(), each, self._p.max_lean_usdc))
                    shares = math.floor(shares * 100.0) / 100.0
                    if shares < self._p.min_shares:
                        continue
                if e.mode == "taker":
                    avail = yes.ask_size if e.side == "YES" else yes.bid_size
                    shares = min(shares, math.floor(avail * 100.0) / 100.0)
                    if shares < self._p.min_shares or shares * e.price < self._p.min_taker_usdc:
                        continue
                    if await self._take(pm, meta, e, shares, dirn, now):
                        break
                    continue
                if shares <= 0.0:
                    continue
                if await self._post(pm, meta, e, shares, dirn, now):
                    break

    async def _post(self, pm: PriceMarket, meta: dict, e: sig.Entry, shares: float, dirn: int, now: float) -> bool:
        tick = self._tick(pm)
        if not await self._ready(pm, now):
            self._cooldown[pm.condition_id] = now + _RETRY_S
            return False
        if abs(self._tick(pm) - tick) > 1e-12:
            return False                            # priced on a stale tick: again next poll
        token = pm.yes_token if e.side == "YES" else pm.no_token
        fair = e.p_win - sig.vrp_buffer(e.p_win, self._p)
        if self._dry_run:
            logger.info("OptionsGuard | would bid %.2f %s @ %.3f (fair %.3f, edge %.3f) | %s",
                        shares, e.side, e.price, fair, e.edge, pm.question[:56])
            self._cooldown[pm.condition_id] = now + _RETRY_S
            return False
        try:
            resp = await self._client.post_maker_order(token_id=token, side="BUY", desired_price=e.price,
                                                       size=shares)
        except Exception as exc:  # noqa: BLE001
            logger.warning("OptionsGuard | bid failed on %s: %s", pm.question[:48], exc)
            self._cooldown[pm.condition_id] = now + _RETRY_S
            return False
        oid = str((resp or {}).get("order_id") or (resp or {}).get("orderID") or "").lower()
        if not oid:
            logger.warning("OptionsGuard | bid refused on %s: %s", pm.question[:48], resp)
            self._cooldown[pm.condition_id] = now + _RETRY_S
            return False
        placed = float((resp or {}).get("price") or e.price)
        self._bids[pm.condition_id] = Bid(oid=oid, cid=pm.condition_id, side=e.side, token=token, price=placed,
                                          shares=shares, edge=fair - placed, fair=fair, posted=now, dirn=dirn,
                                          meta=meta)
        self._orders[oid] = {"cid": pm.condition_id, "side": e.side, "token": token, "price": placed,
                             "edge": fair - placed, "dir": dirn, "posted": now, "meta": meta}
        logger.info("OptionsGuard | bid %.2f %s @ %.3f resting (fair %.3f, edge %.3f) | %s",
                    shares, e.side, placed, fair, fair - placed, pm.question[:56])
        self._save()
        return True

    async def _take(self, pm: PriceMarket, meta: dict, e: sig.Entry, shares: float, dirn: int, now: float) -> bool:
        if not await self._ready(pm, now):
            self._cooldown[pm.condition_id] = now + _RETRY_S
            return False
        token = pm.yes_token if e.side == "YES" else pm.no_token
        if self._dry_run:
            logger.info("OptionsGuard | would buy %.2f %s @ %.3f as a taker (edge %.3f) | %s",
                        shares, e.side, e.price, e.edge, pm.question[:56])
            self._cooldown[pm.condition_id] = now + _RETRY_S
            return False
        try:
            resp = await self._client.post_order(token_id=token, side="BUY", price=e.price, size=shares,
                                                 _order_type="FAK")
        except Exception as exc:  # noqa: BLE001
            logger.warning("OptionsGuard | buy failed on %s: %s", pm.question[:48], exc)
            self._cooldown[pm.condition_id] = now + _RETRY_S
            return False
        if str((resp or {}).get("status", "")).strip().lower() not in _FILLED_STATUSES:
            logger.info("OptionsGuard | buy not filled on %s: %s", pm.question[:48], resp)
            self._cooldown[pm.condition_id] = now + _RETRY_S
            return False
        spent, bought = filled_buy(resp, shares, e.price)
        if bought <= _SHARE_EPS:
            return False
        cost = spent + bought * sig.taker_fee(spent / bought, pm.fee_rate)
        self._wallet_moved(now)
        self._positions[pm.condition_id] = Position(
            cid=pm.condition_id, title=pm.question, coin=pm.coin, side=e.side, token=token, shares=bought,
            cost=cost, edge=e.edge, opened=now, expiry=pm.expiry_ts, dirn=dirn, mode="taker", meta=meta)
        logger.info("OptionsGuard | bought %.2f %s for %.4f USDC as a taker (edge %.3f) | %s",
                    bought, e.side, cost, e.edge, pm.question[:56])
        await self._say(f"📈 OPTIONS — bought {bought:.2f} {e.side} @ {spent / bought:.3f} (taker)\n"
                        f"  {pm.question[:64]}")
        self._save()
        return True

    # ── the stop ──────────────────────────────────────────────────────────────

    async def _check_stop(self, now: float) -> None:
        if self._stopped:
            return
        result = self.result()
        if result <= -self._max_loss:
            self._stopped = f"the result reached {result:+.2f} USDC, the limit is -{self._max_loss:.2f}"
            for b in list(self._bids.values()):
                await self._cancel(b, "stopped", now)
            self._save()
            logger.warning("OptionsGuard | STOPPED: %s | %d position(s) still held", self._stopped,
                           len(self._positions))
            await self._say(f"⚠️ OPTIONS STOPPED — {self._stopped}\n  bids cancelled, nothing new opens; "
                            f"{len(self._positions)} position(s) still held; they are sold or settled as before.",
                            kind="critical")

    async def _say(self, text: str, *, kind: str = "trade") -> None:
        try:
            await self._notifier.notify(text, kind=kind)
        except Exception as exc:  # noqa: BLE001
            logger.warning("OptionsGuard | notify failed: %s", exc)
