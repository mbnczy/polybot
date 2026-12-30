"""
telemetry/telegram.py
─────────────────────
Two-way async Telegram Bot — Arbitrage Edition.

Outbound (push notifications)
──────────────────────────────
Messages are sent via the raw Telegram Bot HTTP API through a persistent
aiohttp.ClientSession.  This path is fully independent of the command listener
and works from the first line of main() with zero initialisation overhead.

Inbound (command & control)
────────────────────────────
A python-telegram-bot v20 Application polls the Bot API for updates and
dispatches command handlers.  The polling loop runs inside `run_listener()`,
a long-running coroutine that is added to asyncio.gather alongside the trading
loops so it never blocks the hot path.

All inbound commands are gated on TELEGRAM_CHAT_ID.  Any update from a
different chat is silently dropped before handler logic executes.

Supported commands
──────────────────
  /status   — Returns current USDC balance (starting_balance + session_pnl),
               daily PnL from the CircuitBreaker, and count of open positions.
  /halt     — Manual kill switch: cancels all orders, sets the shutdown event,
               and cancels all asyncio tasks.  The callback is supplied by
               main.py via TelegramNotifier.set_halt_callback().

Parse-mode policy
─────────────────
All structured alerts use HTML parse mode.  HTML is safer than MarkdownV2 for
numeric bot output because floats, dashes, and USDC values contain characters
(- . +) that MarkdownV2 requires escaping.

Graceful degradation
────────────────────
If TELEGRAM_BOT_TOKEN or TELEGRAM_CHAT_ID are absent or blank the notifier
silently drops all messages and the command listener sleeps indefinitely.

Environment variables
─────────────────────
  TELEGRAM_BOT_TOKEN   bot token from @BotFather
  TELEGRAM_CHAT_ID     numeric chat / channel ID (authorised operator chat)
"""

from __future__ import annotations

import asyncio
import html
import logging
import os
import re
import time
from typing import Callable, Coroutine, Optional

import aiohttp
from telegram import Update
from telegram.ext import Application, CommandHandler, ContextTypes

from core import market_titles     # dependency-free registry

logger = logging.getLogger(__name__)

_API_BASE = "https://api.telegram.org"

# ── What goes out ─────────────────────────────────────────────────────────────
# TELEGRAM_TRADES_ONLY: send only messages about a transaction that happened — a
# position opened, a leg filled and sold back, an exit, a settlement. Signals,
# resting orders, episodes in which nothing traded, the daily heartbeat and the
# start-up line stay in the journal. Asked for on 2026-10-13, when the chat had
# become a feed of arbitrage notices that never traded.
# TELEGRAM_CRITICAL (on): under that policy the few alerts that need a person
# still go out — a halt, a leg that cannot be sold, inventory nobody watches.

def _env_flag(name: str, default: bool) -> bool:
    raw = os.environ.get(name, "").strip().lower()
    return default if not raw else raw in ("1", "true", "yes", "on")


_TRADE_MARKERS: tuple[str, ...] = (
    "ARB EXECUTED", "POSITION OPENED", "HALF-FILL", "Half-fill on", "EXITED EARLY",
    "EXIT HALF-DONE", "POSITION RESOLVED", "PAIR GUARD RESIDUE", "CTF REDEEMED",
    "SETTLED — mergePositions", "NEG RISK ARB |",
)
_CRITICAL_MARKERS: tuple[str, ...] = (
    "CRITICAL ERROR", "MANUAL INTERVENTION", "Manual decision", "halted",
    "UNWIND FAILED", "SETTLE FAILED", "REVERTED", "MERGE FAILED", "RECONCILE",
    "felügyelet nélkül", "would not cancel", "still held", "still unsold",
    "EXECUTION ERROR", "SUBMIT ERROR", "cancel_all_orders failed",
)
# An outcome line that says shares changed hands: a fill, a flatten, an unwind,
# a realised result — and not "no fill" or "rested … with no fill".
_TRADED_RE = re.compile(
    r"(?<!no )\bfilled\b|half-fill|flatten|unwound|\bnaked\b|completed as taker|pnl=",
    re.IGNORECASE,
)
# The exchange refusing an order, in its own words. These say "filled" about an
# order that did not fill: "order couldn't be fully filled. FOK orders are fully
# filled or killed." The pair path only raises when both legs failed.
_REFUSED_RE = re.compile(
    r"execution failed|couldn't be fully filled|fully filled or killed|invalid amount",
    re.IGNORECASE,
)


def says_traded(text: str) -> bool:
    """Whether an episode's outcome line reports a transaction that happened."""
    text = text or ""
    return bool(_TRADED_RE.search(text)) and not _REFUSED_RE.search(text)


def message_kind(text: str) -> str:
    """ "trade", "critical" or "info": what a message is about, for the policy."""
    text = text or ""
    if any(m in text for m in _TRADE_MARKERS):
        return "trade"
    if "NegRisk bundle on" in text and says_traded(text):
        return "trade"
    # Nothing traded and nobody has anything to do about it.
    if "ARB EXECUTION ERROR" in text and _REFUSED_RE.search(text):
        return "info"
    if any(m in text for m in _CRITICAL_MARKERS):
        return "critical"
    return "info"


def _scrub(text: object) -> str:
    """
    Strip bot tokens out of text destined for the log.

    aiohttp/httpx embed the full request URL in their exception messages, and
    the Telegram API puts the bot token in the path -- so logging a raw
    exception leaks the credential into the journal.
    """
    out = str(text)
    tok = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    if tok:
        out = out.replace(tok, "<REDACTED>")
    # belt and braces: catch any bot<digits>:<secret> pattern, incl. a stale token
    out = re.sub(r"bot\d+:[A-Za-z0-9_-]+", "bot<REDACTED>", out)
    return out


def _h(value: object) -> str:
    """HTML-escape a value for safe insertion into a Telegram HTML message."""
    return html.escape(str(value))


def _market(condition_id: str) -> str:
    """
    Human name for a market, HTML-escaped, falling back to the truncated ID.

    Alerts previously identified markets only by a hex condition ID, which is
    unreadable when reviewing what the bot actually traded. The scanner already
    knows every question text (core.market_titles), so use it.
    """
    title = market_titles.title(condition_id)
    if title:
        return f"{_h(title)}\n<code>{_h(condition_id[:16])}…</code>"
    return f"<code>{_h(condition_id[:24])}…</code>"


class TelegramNotifier:
    """
    Two-way async Telegram client.

    Outbound messages use a persistent aiohttp.ClientSession (low overhead,
    no initialisation dependency).  Inbound commands are handled by a
    python-telegram-bot Application whose polling loop runs inside
    `run_listener()`.

    Usage::

        notifier = TelegramNotifier(on_status=breaker.status_dict)
        notifier.set_halt_callback(do_halt_coroutine)

        # In asyncio.gather:
        await asyncio.gather(
            ...,
            notifier.run_listener(),
        )

        # Send from anywhere:
        await notifier.notify("Bot online")
        await notifier.close()
    """

    def __init__(
        self,
        *,
        on_status: Optional[Callable[[], dict]] = None,
    ) -> None:
        self._token:   Optional[str] = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip() or None
        self._chat_id: Optional[str] = os.environ.get("TELEGRAM_CHAT_ID",   "").strip() or None
        self._session: Optional[aiohttp.ClientSession] = None
        self._enabled  = bool(self._token and self._chat_id)
        # See "What goes out" at the top of the module.
        self._trades_only = _env_flag("TELEGRAM_TRADES_ONLY", False)
        self._critical    = _env_flag("TELEGRAM_CRITICAL", True)
        if self._trades_only:
            logger.info(
                "TelegramNotifier | only transactions that happened are sent%s",
                " and critical alerts" if self._critical else "",
            )

        # Callbacks — on_halt is set after construction to avoid circular refs
        self._on_status: Optional[Callable[[], dict]]           = on_status
        self._on_halt:   Optional[Callable[[], Coroutine]]      = None

        # ── Arb-detection alert throttling ────────────────────────────────────
        # At high signal frequency, alerting on every detection would flood the
        # chat and trip Telegram's rate limit. Gate alerts behind a per-market
        # cooldown and a minimum-edge floor (both env-tunable).
        self._arb_cooldown_s: float = float(
            os.environ.get("ARB_ALERT_COOLDOWN_S", "300")
        )
        self._arb_min_bps: float = float(
            os.environ.get("ARB_ALERT_MIN_BPS", "0")
        )
        self._last_arb_alert: dict[str, float] = {}   # condition_id → monotonic ts
        # condition_id -> in-flight arb episode (see send_arb_summary)
        self._episodes: dict[str, dict] = {}

        # python-telegram-bot Application (command listener only)
        self._closing: bool = False
        self._app: Optional[Application] = None
        if self._enabled:
            self._app = self._build_app()
            logger.info("TelegramNotifier ready | chat_id=%s", self._chat_id)
        else:
            logger.warning(
                "TelegramNotifier disabled — TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID not set"
            )

    # ──────────────────────────────────────────────────────────────────────────
    # Halt callback (set after construction to break circular reference)
    # ──────────────────────────────────────────────────────────────────────────

    def _build_app(self) -> Application:
        """
        Construct the python-telegram-bot Application with explicit timeouts.

        The defaults (5 s connect) are too tight for a lossy path to
        api.telegram.org: a dropped SYN alone exceeds the budget before TCP
        can retransmit, which killed the listener at startup every boot.
        Rebuilt on each supervisor retry -- a part-initialised Application
        cannot safely be re-entered.
        """
        app = (
            Application.builder()
            .token(self._token)
            .connect_timeout(20.0)
            .read_timeout(20.0)
            .write_timeout(20.0)
            .pool_timeout(20.0)
            .get_updates_connect_timeout(20.0)
            .get_updates_read_timeout(40.0)
            .build()
        )
        app.add_handler(CommandHandler("status", self._cmd_status))
        app.add_handler(CommandHandler("halt",   self._cmd_halt))
        return app

    def set_halt_callback(self, cb: Callable[[], Coroutine]) -> None:
        """Attach the coroutine that will be awaited when /halt is received."""
        self._on_halt = cb

    # ──────────────────────────────────────────────────────────────────────────
    # Lifecycle
    # ──────────────────────────────────────────────────────────────────────────

    async def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            # The path to api.telegram.org intermittently resets/blackholes
            # connections. Cap connect separately so a dead attempt fails fast
            # and the retry in notify() gets a fresh connection quickly,
            # rather than burning the whole 10 s budget on one hung connect.
            self._session = aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=15, sock_connect=4, sock_read=10)
            )
        return self._session

    async def close(self) -> None:
        """Close the underlying HTTP session (call on shutdown)."""
        # Signals run_listener()'s supervisor to stop retrying. Without this the
        # retry loop keeps the process alive after main() has finished, and
        # systemd SIGKILLs the unit at TimeoutStopSec.
        self._closing = True
        if self._session and not self._session.closed:
            await self._session.close()

    # ──────────────────────────────────────────────────────────────────────────
    # Core outbound send (aiohttp — no dependency on the Application lifecycle)
    # ──────────────────────────────────────────────────────────────────────────

    def _allowed(self, text: str, kind: Optional[str]) -> bool:
        """Whether the policy lets this message out (TELEGRAM_TRADES_ONLY)."""
        if not self._trades_only:
            return True
        kind = kind or message_kind(text)
        return kind == "trade" or (kind == "critical" and self._critical)

    async def notify(self, text: str, *, parse_mode: Optional[str] = None,
                     kind: Optional[str] = None) -> bool:
        """
        Send a message to the configured chat.

        `kind` ("trade", "critical", "info") says what the message is about when
        the caller knows; otherwise it is read off the text (message_kind).

        Returns True on success, False on any error or when the policy holds the
        message back (non-raising).
        """
        if not self._enabled:
            logger.debug("Telegram notify (noop): %s", text[:80])
            return False
        if not self._allowed(text, kind):
            logger.debug("Telegram held back (no transaction): %s", text[:80])
            return False

        url     = f"{_API_BASE}/bot{self._token}/sendMessage"
        payload: dict = {"chat_id": self._chat_id, "text": text}
        if parse_mode:
            payload["parse_mode"] = parse_mode

        # ~35 % of connections to api.telegram.org fail from this host, so a
        # single attempt silently drops roughly a third of all alerts. Retry
        # transient failures only; 4xx (bad token/chat_id, rate limit) is
        # permanent and must not be hammered. _fire() detaches delivery, so
        # these waits never touch the trading hot path.
        attempts  = 5
        last_err: object = None
        for attempt in range(1, attempts + 1):
            try:
                session = await self._get_session()
                async with session.post(url, json=payload) as resp:
                    if resp.status == 200:
                        logger.debug("Telegram OK | %s", text[:60])
                        return True
                    body = await resp.text()
                    if 400 <= resp.status < 500:
                        logger.error(
                            "Telegram error %d (permanent): %s",
                            resp.status, body[:200],
                        )
                        return False
                    last_err = f"HTTP {resp.status}: {body[:200]}"
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                last_err = exc
            if attempt < attempts:
                await asyncio.sleep(min(0.5 * (2 ** (attempt - 1)), 4.0))
        logger.error(
            "Telegram send failed after %d attempts: %s",
            attempts, _scrub(last_err),
        )
        return False

    # ──────────────────────────────────────────────────────────────────────────
    # Convenience helpers
    # ──────────────────────────────────────────────────────────────────────────

    async def alert(self, title: str, body: str) -> bool:
        """Send a two-line HTML alert: bold title + body."""
        return await self.notify(
            f"<b>{_h(title)}</b>\n{_h(body)}",
            parse_mode="HTML",
        )

    async def heartbeat(
        self,
        status:    dict,
        *,
        extra:     Optional[dict] = None,
        positions: Optional[list] = None,
    ) -> bool:
        """
        Send a grouped health summary via HTML.

        `status` is CircuitBreaker.status_dict(). `extra` carries scanning and
        config context (market counts, tuner-adjusted margin, NegRisk mode).
        `positions` is the output of PolyClient.open_positions_detail() — the
        actual shares held, named by market rather than by condition ID.

        At the default daily cadence this is the one message a day, so it is
        grouped for reading rather than dumped as raw keys.
        """
        extra = extra or {}
        L: list[str] = ["<b>📊 Polybot — Daily Heartbeat</b>"]

        if extra.get("uptime_h") is not None:
            L.append(f"<i>uptime {_h(extra['uptime_h'])}</i>")

        L.append("")
        L.append("<b>Balance</b>")
        L.append(f"  collateral   <code>{_h(round(status.get('starting_balance', 0.0), 4))}</code> pUSD")
        L.append(f"  session P&amp;L  <code>{_h(status.get('session_pnl', 0.0)):}</code>")
        L.append(f"  daily P&amp;L    <code>{_h(status.get('daily_pnl', 0.0))}</code>"
                 f" (limit <code>{_h(status.get('daily_loss_limit'))}</code>)")

        L.append("")
        L.append("<b>Scanning</b>")
        L.append(f"  markets      <code>{_h(extra.get('markets', '?'))}</code>"
                 f" across <code>{_h(extra.get('shards', '?'))}</code> shards")
        L.append(f"  named        <code>{_h(extra.get('titles_known', '?'))}</code>")

        L.append("")
        L.append("<b>Activity</b>")
        L.append(f"  orders passed  <code>{_h(status.get('orders_passed', 0))}</code>")
        L.append(f"  orders blocked <code>{_h(status.get('orders_blocked', 0))}</code>")
        L.append(f"  open positions <code>{_h(status.get('open_positions', 0))}</code>"
                 f" / <code>{_h(extra.get('max_positions', '?'))}</code>")
        L.append(f"  breaker        <code>{'TRIPPED' if status.get('tripped') else 'ok'}</code>")
        if status.get("paused_until"):
            L.append(f"  buying paused  <code>until {_h(status['paused_until'])}</code> (daily loss limit)")

        L.append("")
        L.append("<b>Config</b>")
        L.append(f"  net margin   <code>{_h(extra.get('net_margin', '?'))}</code>"
                 f" (tuner-adjusted)")
        L.append(f"  pair cap     <code>{_h(status.get('pair_cap_usdc'))}</code> USDC")
        L.append(f"  negrisk      <code>{_h(extra.get('negrisk_mode', '?'))}</code>"
                 f" @ <code>{_h(extra.get('negrisk_edge', '?'))}</code>")

        L.append("")
        L.append("<b>Active shares</b>")
        if positions is None:
            L.append("  <i>unavailable (query failed)</i>")
        elif not positions:
            L.append("  none — fully in cash")
        else:
            for p in positions[:10]:
                L.append(
                    f"  <b>{_h(p.get('title', '?'))}</b>\n"
                    f"    {_h(p.get('size'))} × {_h(p.get('outcome'))} "
                    f"@ {_h(p.get('avg_price'))} → now {_h(p.get('cur_price'))} "
                    f"(P&amp;L <code>{_h(round(p.get('pnl', 0.0), 4))}</code>)"
                )
            if len(positions) > 10:
                L.append(f"  <i>… and {len(positions) - 10} more</i>")

        return await self.notify("\n".join(L), parse_mode="HTML")

    # ──────────────────────────────────────────────────────────────────────────
    # Fire-and-forget helpers (never block the trading loop)
    # ──────────────────────────────────────────────────────────────────────────

    def _fire(self, text: str, *, parse_mode: Optional[str] = None,
              kind: Optional[str] = None) -> None:
        """
        Schedule a background delivery task via asyncio.create_task().

        Returns immediately; the HTTP round-trip is fully detached from the
        caller so the hot trading path is never stalled on network I/O.
        """
        if not self._enabled:
            logger.debug("Telegram fire (noop): %s", text[:80])
            return
        if not self._allowed(text, kind):
            logger.debug("Telegram held back (no transaction): %s", text[:80])
            return
        asyncio.create_task(
            self.notify(text, parse_mode=parse_mode, kind=kind),
            name="tg-deliver",
        )

    # ──────────────────────────────────────────────────────────────────────────
    # Typed trade-execution alert — Arbitrage Edition
    # ──────────────────────────────────────────────────────────────────────────

    async def send_trade_execution(
        self,
        condition_id:      str,
        yes_token_id:      str,
        no_token_id:       str,
        yes_ask:           float,
        no_ask:            float,
        n_shares:          float,
        combined_cost:     float,
        guaranteed_profit: float,
    ) -> None:
        """Non-blocking arbitrage execution notification via HTML."""
        total_deployed = round(n_shares * combined_cost, 4)
        spread_bps     = round((1.0 - combined_cost) * 10_000, 1)

        text = (
            f"<b>ARB EXECUTED</b>\n"
            f"<b>Market:</b> {_market(condition_id)}\n"
            f"<b>YES token:</b>  <code>{_h(yes_token_id[:16])}…</code>\n"
            f"<b>NO token:</b>   <code>{_h(no_token_id[:16])}…</code>\n"
            f"<b>YES price:</b>  <code>{yes_ask:.4f} USDC</code>\n"
            f"<b>NO price:</b>   <code>{no_ask:.4f} USDC</code>\n"
            f"<b>Combined:</b>   <code>{combined_cost:.6f} USDC/pair</code>\n"
            f"<b>Edge:</b>       <code>{spread_bps:.1f} bps</code>\n"
            f"<b>Shares:</b>     <code>{n_shares:.2f}</code>\n"
            f"<b>Deployed:</b>   <code>{total_deployed:.4f} USDC</code>\n"
            f"<b>Profit:</b>     <code>+{guaranteed_profit:.6f} USDC (guaranteed)</code>"
        )
        self._fire(text, parse_mode="HTML")

    async def send_critical_error(self, error_message: str) -> None:
        """Non-blocking critical error notification (circuit trip, timeout, etc.)."""
        text = f"<b>CRITICAL ERROR</b>\n<code>{_h(error_message)}</code>"
        self._fire(text, parse_mode="HTML")

    # ──────────────────────────────────────────────────────────────────────────
    # Real-time arb DETECTION alert (fires on signal, before/independent of fill)
    # ──────────────────────────────────────────────────────────────────────────

    # ──────────────────────────────────────────────────────────────────────────
    # Consolidated arb episodes
    #
    # One opportunity used to produce three or four separate messages — a
    # DETECTED on the signal, an EXECUTED or a guard notice on the outcome, and
    # a WINDOW CLOSED with the duration — arriving out of order and often
    # minutes apart. Reading them meant reassembling one event from fragments
    # scattered through a chat.
    #
    # These buffer the episode by market and emit a single summary when the
    # window closes. Nothing is dropped; it is the same information in the order
    # it happened, once.
    # ──────────────────────────────────────────────────────────────────────────

    @staticmethod
    def _blank_episode() -> dict:
        return {
            "detections": 0, "best_edge": 0.0, "yes": 0.0, "no": 0.0,
            "cost": 0.0, "is_maker": False, "category": "",
            "fee_type": "", "fee_rate": None, "events": [],
            "pending": False, "window": None, "skips": {},
        }

    def arb_detected(
        self,
        condition_id:  str,
        combined_cost: float,
        net_edge:      float,
        is_maker:      bool,
        yes_price:     float,
        no_price:      float,
        *,
        category:  str = "",
        fee_type:  str = "",
        fee_rate:  "float | None" = None,
    ) -> None:
        """Record a detection. Fires nothing; the summary carries it."""
        ep = self._episodes.setdefault(condition_id, self._blank_episode())
        if not ep["detections"]:
            ep.update(yes=yes_price, no=no_price, cost=combined_cost,
                      is_maker=is_maker, category=category,
                      fee_type=fee_type, fee_rate=fee_rate)
        ep["detections"] += 1
        edge_bps = round(net_edge * 10_000, 1)
        if edge_bps > ep["best_edge"]:
            ep.update(best_edge=edge_bps, yes=yes_price, no=no_price,
                      cost=combined_cost, is_maker=is_maker)
        if fee_rate is not None and ep.get("fee_rate") is None:
            ep["fee_rate"], ep["fee_type"] = fee_rate, fee_type

    def arb_execution_started(self, condition_id: str) -> None:
        """
        Mark that orders are on the book for this market.

        The PRICE window and the EXECUTION outcome live on very different
        clocks: the window closes in seconds when the quote moves, while a
        maker pair rests for up to MAKER_ORDER_TTL_S (900 s). Summarising at
        window close therefore always reported "nothing — no execution
        attempted", and the real outcome arrived a quarter of an hour later with
        no episode left to attach to — so it was dropped entirely.

        With this set, the window close records its statistics and waits; the
        summary goes out when the outcome is known.
        """
        ep = self._episodes.setdefault(condition_id, self._blank_episode())
        ep["pending"] = True

    def arb_skipped(self, condition_id: str, reason: str) -> None:
        """
        Record why a signal was NOT turned into orders — a busy market, the
        breaker, a size below minimum. Counted per reason rather than listed:
        a busy market skips every tick of a window.

        Without this the summary said "nothing — no execution attempted" for a
        signal a gate had refused, which read as if nothing had been tried.
        """
        ep = self._episodes.setdefault(condition_id, self._blank_episode())
        ep["skips"][reason] = ep["skips"].get(reason, 0) + 1

    def arb_event(self, condition_id: str, text: str,
                  pnl: "float | None" = None) -> None:
        """
        Record the outcome of this market's opportunity — a fill, a flatten, a
        completion, an expiry, a failure. Ordered, kept verbatim.

        An outcome ends the wait for one: the episode is no longer pending. That
        used to be cleared only when the window had already closed, so an
        outcome arriving while the price window was still open left the episode
        pending for good, and its summary was withheld until some later outcome.
        """
        ep = self._episodes.setdefault(condition_id, self._blank_episode())
        ep["events"].append((text, pnl))
        ep["pending"] = False
        # An outcome for an episode whose window already closed: that window was
        # deferred waiting for exactly this, so the story is now complete.
        if ep.get("window") is not None:
            w = ep.pop("window")
            ep["pending"] = False
            self.send_arb_summary(condition_id, *w)

    def send_arb_summary(
        self,
        condition_id:  str,
        duration_s:    float,
        peak_edge_bps: float,
        ticks:         int,
        is_maker:      bool,
        *,
        still_open: bool = False,
    ) -> None:
        """Emit the whole episode as one message and forget it."""
        if not self._enabled:
            self._episodes.pop(condition_id, None)
            return

        # Orders are still on the book: hold the window statistics and let the
        # outcome trigger the summary. Without this the message goes out while
        # the answer is still 15 minutes away, and always reads "nothing".
        ep = self._episodes.get(condition_id)
        if ep is not None and ep.get("pending") and not still_open:
            ep["window"] = (duration_s, peak_edge_bps, ticks, is_maker)
            return

        ep = self._episodes.pop(condition_id, None)

        # A window with no detection and nothing that happened is not worth a
        # message — that is just a price that briefly looked interesting.
        if ep is None and peak_edge_bps < self._arb_min_bps:
            return
        if ep is not None and not ep["events"] and peak_edge_bps < self._arb_min_bps:
            return

        path  = "MAKER" if is_maker else "TAKER"
        title = "ARB WINDOW OPEN AT SHUTDOWN" if still_open else "ARB EPISODE"
        lines = [
            f"<b>{title}</b> ({path})",
            f"<b>Market:</b> {_market(condition_id)}",
        ]
        if ep and ep.get("fee_type"):
            lines.append(f"<b>Fee type:</b> <code>{_h(ep['fee_type'])}</code>")
        lines += [
            f"<b>Duration:</b>  <code>{duration_s:.2f} s</code>",
            f"<b>Peak edge:</b> <code>{peak_edge_bps:.1f} bps</code>",
            f"<b>Ticks:</b>     <code>{ticks}</code>",
        ]
        if ep and ep["detections"]:
            lines.append(
                f"<b>Signals:</b>   <code>{ep['detections']}</code> "
                f"(best {ep['best_edge']:.1f} bps at "
                f"YES {ep['yes']:.4f} / NO {ep['no']:.4f})"
            )
            rate = ep.get("fee_rate")
            if rate is not None:
                both = 0.0
                for label, px in (("YES", ep["yes"]), ("NO ", ep["no"])):
                    if 0.0 < px < 1.0:
                        lines.append(
                            f"  <code>{label} {rate:.2f} × (1−{px:.4f}) "
                            f"= {rate * (1.0 - px) * 100:.3f}%</code>"
                        )
                        both += rate * (1.0 - px) * px
                if both > 0:
                    lines.append(
                        f"  <code>both legs = {both:.5f} USDC/pair "
                        f"({both * 10_000:.1f} bps)</code>"
                    )
        skips = (ep or {}).get("skips") or {}
        if ep and (ep["events"] or skips):
            lines.append("<b>What happened:</b>")
            for reason, n in sorted(skips.items(), key=lambda kv: -kv[1]):
                lines.append(f"  • not placed {n}× — {_h(reason)}")
            total = 0.0
            for text, pnl in ep["events"]:
                suffix = f" <code>{pnl:+.4f}</code>" if pnl is not None else ""
                lines.append(f"  • {_h(text)}{suffix}")
                if pnl is not None:
                    total += pnl
            if any(p is not None for _, p in ep["events"]):
                lines.append(f"<b>Realised:</b>  <code>{total:+.4f} USDC</code>")
        elif ep and ep["detections"]:
            lines.append("<b>What happened:</b> nothing — no execution attempted")

        # One line per message sent, so what the channel said can be counted.
        if ep and ep["events"]:
            outcome = ep["events"][-1][0]
        elif skips:
            outcome = "not placed: " + ", ".join(f"{r} ×{n}" for r, n in skips.items())
        elif ep and ep["detections"]:
            outcome = "no execution attempted"
        else:
            outcome = "no signal"
        # An episode is a transaction only if one of its outcomes traded: a
        # signal that was skipped, or orders that rested and expired, is not.
        traded = bool(ep) and any(
            pnl is not None or says_traded(text) for text, pnl in ep["events"])
        kind = "trade" if traded else "info"
        logger.info(
            "ARB EPISODE %s | %s %s | %.2fs peak %.1f bps | signals %d | %s",
            "sent" if self._allowed("", kind) else "kept off Telegram (nothing traded)",
            path, condition_id[:16], duration_s, peak_edge_bps,
            (ep or {}).get("detections", 0), str(outcome)[:160],
        )
        self._fire("\n".join(lines), parse_mode="HTML", kind=kind)

    def send_arb_detected(
        self,
        condition_id:  str,
        combined_cost: float,
        net_edge:      float,
        is_maker:      bool,
        yes_price:     float,
        no_price:      float,
        *,
        category:      str = "",
        fee_type:      str = "",
        fee_rate:      "float | None" = None,
    ) -> None:
        """
        Fire a non-blocking alert the moment an arbitrage signal is detected —
        independent of whether it later executes or is blocked by the circuit
        breaker.  Distinct from `send_trade_execution` (which fires only on a
        confirmed fill).

        Throttling
        ──────────
        • Per-market cooldown (ARB_ALERT_COOLDOWN_S, default 300 s): the same
          condition_id will not alert again until the cooldown elapses.
        • Minimum-edge floor (ARB_ALERT_MIN_BPS, default 0): signals below this
          edge are not alerted (still traded — this only gates the notification).

        Returns immediately; delivery is detached via `_fire`.
        """
        if not self._enabled:
            return

        edge_bps = round(net_edge * 10_000, 1)
        if edge_bps < self._arb_min_bps:
            return

        now = time.monotonic()
        last = self._last_arb_alert.get(condition_id)
        if last is not None and (now - last) < self._arb_cooldown_s:
            return   # still in cooldown for this market
        self._last_arb_alert[condition_id] = now

        path = "MAKER" if is_maker else "TAKER"
        lines = [
            f"<b>ARB DETECTED</b> ({path})",
            f"<b>Market:</b> {_market(condition_id)}",
        ]
        if category:
            lines.append(f"<b>Category:</b> <code>{_h(category)}</code>")
        if fee_type:
            lines.append(f"<b>Fee type:</b> <code>{_h(fee_type)}</code>")
        lines += [
            f"<b>YES:</b>      <code>{yes_price:.4f}</code>",
            f"<b>NO:</b>       <code>{no_price:.4f}</code>",
            f"<b>Combined:</b> <code>{combined_cost:.6f} USDC/pair</code>",
            f"<b>Edge:</b>     <code>{edge_bps:.1f} bps</code>",
        ]
        if fee_rate is not None:
            # Taker fee is rate x (1 - p) of notional and is charged PER LEG, so
            # the cheap leg costs several times what the expensive one does.
            # Spelling the substitution out is the point: a 224 bps edge next to
            # a 3.5% fee on one of its legs is not the trade it appears to be,
            # and that comparison is impossible to make from a rate alone.
            lines.append(
                f"<b>Fee rate:</b> <code>{fee_rate:.2f}</code> "
                f"(taker only, maker 0)"
            )
            for label, px in (("YES", yes_price), ("NO ", no_price)):
                if 0.0 < px < 1.0:
                    pct = fee_rate * (1.0 - px)
                    lines.append(
                        f"  <code>{label} {fee_rate:.2f} × (1−{px:.4f}) "
                        f"= {pct * 100:.3f}%</code>"
                    )
            if 0.0 < yes_price < 1.0 and 0.0 < no_price < 1.0:
                both = fee_rate * (1.0 - yes_price) * yes_price + \
                       fee_rate * (1.0 - no_price) * no_price
                lines.append(
                    f"  <code>both legs = {both:.5f} USDC/pair "
                    f"({both * 10_000:.1f} bps of the edge)</code>"
                )
        self._fire("\n".join(lines), parse_mode="HTML")

    def send_arb_duration(
        self,
        condition_id:  str,
        duration_s:    float,
        peak_edge_bps: float,
        ticks:         int,
        is_maker:      bool,
        *,
        still_open:    bool = False,
    ) -> None:
        """
        Non-blocking alert reporting how long a market's arbitrage window lasted
        (first detected → closed).  Fired by the duration tracker on close (or,
        with still_open=True, for windows still open at shutdown).
        """
        if not self._enabled:
            return
        path  = "MAKER" if is_maker else "TAKER"
        title = "ARB WINDOW OPEN AT SHUTDOWN" if still_open else "ARB WINDOW CLOSED"
        text = (
            f"<b>{title}</b> ({path})\n"
            f"<b>Market:</b> {_market(condition_id)}\n"
            f"<b>Duration:</b>  <code>{duration_s:.2f} s</code>\n"
            f"<b>Peak edge:</b> <code>{peak_edge_bps:.1f} bps</code>\n"
            f"<b>Ticks:</b>     <code>{ticks}</code>"
        )
        self._fire(text, parse_mode="HTML")

    # ──────────────────────────────────────────────────────────────────────────
    # Inbound command handlers (python-telegram-bot)
    # ──────────────────────────────────────────────────────────────────────────

    async def _is_authorized(self, update: Update) -> bool:
        """Return True only if the update originates from the configured chat."""
        return (
            update.effective_chat is not None
            and str(update.effective_chat.id) == self._chat_id
        )

    async def _cmd_status(
        self, update: Update, _context: ContextTypes.DEFAULT_TYPE
    ) -> None:
        """
        /status — report USDC balance, daily PnL, and open positions.

        Data is sourced from the CircuitBreaker.status_dict() callback supplied
        at construction time.  If no callback is configured, reports unavailable.
        """
        if not await self._is_authorized(update):
            return

        if self._on_status is not None:
            try:
                raw = self._on_status()
                # Derive current USDC balance from starting_balance + session_pnl
                usdc_balance = round(
                    raw.get("starting_balance", 0.0) + raw.get("session_pnl", 0.0), 4
                )
                daily_pnl      = raw.get("daily_pnl", 0.0)
                open_positions = raw.get("open_positions", 0)

                text = (
                    "<b>Bot Status</b>\n"
                    f"  USDC balance:    <code>{usdc_balance:.4f}</code>\n"
                    f"  Daily PnL:       <code>{daily_pnl:+.4f}</code>\n"
                    f"  Open positions:  <code>{open_positions}</code>\n"
                    f"  Session PnL:     <code>{raw.get('session_pnl', 0.0):+.4f}</code>\n"
                    f"  Daily loss limit:<code>{raw.get('daily_loss_limit', 'n/a')}</code>"
                )
                if raw.get("paused_until"):
                    text += f"\n  Buying paused until <code>{_h(raw['paused_until'])}</code>"
            except Exception as exc:  # noqa: BLE001
                logger.error("Error building /status reply: %s", exc)
                text = f"<b>Status error</b>\n<code>{_h(exc)}</code>"
        else:
            text = "<b>Status unavailable</b> — no callback configured"

        try:
            await update.message.reply_text(text, parse_mode="HTML")
        except Exception as exc:  # noqa: BLE001
            logger.error("Failed to send /status reply: %s", exc)

    async def _cmd_halt(
        self, update: Update, _context: ContextTypes.DEFAULT_TYPE
    ) -> None:
        """
        /halt — manual kill switch.

        Sends an acknowledgement, then schedules the halt coroutine as a
        background asyncio task so this handler returns immediately and the
        updater is not blocked.  The halt coroutine (supplied by main.py)
        cancels all open orders and all asyncio tasks.
        """
        if not await self._is_authorized(update):
            return

        logger.critical("Manual HALT triggered via Telegram /halt command")

        try:
            await update.message.reply_text(
                "<b>HALT INITIATED</b>\n"
                "Cancelling all open orders and shutting down the bot...",
                parse_mode="HTML",
            )
        except Exception as exc:  # noqa: BLE001
            logger.error("Failed to send /halt ack: %s", exc)

        if self._on_halt is not None:
            # Fire-and-forget: schedule halt without blocking the updater
            asyncio.ensure_future(self._on_halt())
        else:
            logger.error("/halt received but no halt callback is configured")

    # ──────────────────────────────────────────────────────────────────────────
    # Command listener coroutine
    # ──────────────────────────────────────────────────────────────────────────

    async def run_listener(self) -> None:
        """
        Long-running coroutine that polls the Telegram Bot API for commands.

        Designed to run concurrently inside asyncio.gather alongside the
        trading loops.  It does NOT block the hot path: the updater's polling
        tasks are dispatched as asyncio background tasks by python-telegram-bot.

        Cancelled cleanly when the parent gather is cancelled or when /halt
        fires task cancellation across the bot.
        """
        if not self._enabled or self._app is None:
            logger.info("Telegram command listener disabled — sleeping")
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                return
            return

        logger.info(
            "Telegram command listener starting (long-polling) | "
            "commands: /status /halt"
        )
        # Supervised: a transient failure must never permanently disarm /halt.
        # The path to api.telegram.org drops a significant share of connections,
        # so start_polling() can fail on any given attempt. Retry with backoff
        # instead of letting the coroutine die (which silently lost the kill
        # switch while the bot kept trading).
        backoff  = 5.0
        attempt  = 0
        while True:
            attempt += 1
            try:
                async with self._app:
                    await self._app.start()
                    await self._app.updater.start_polling(drop_pending_updates=True)
                    logger.info(
                        "Telegram command listener active (attempt %d)", attempt
                    )
                    backoff = 5.0          # reset once a start has succeeded
                    try:
                        # Hold here; cancelled by the gather when the bot shuts down.
                        await asyncio.Event().wait()
                    except asyncio.CancelledError:
                        pass
                    finally:
                        await self._app.updater.stop()
                        await self._app.stop()
                        logger.info("Telegram command listener stopped")
                return                     # clean shutdown -- do not retry
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                if self._closing:
                    logger.info(
                        "Telegram command listener stopping (shutdown in "
                        "progress): %s", _scrub(exc),
                    )
                    return
                logger.warning(
                    "Telegram command listener failed (attempt %d): %s -- "
                    "retrying in %.0fs", attempt, _scrub(exc), backoff,
                )
                await asyncio.sleep(backoff)
                if self._closing:          # shutdown may land during the wait
                    return
                backoff = min(backoff * 2, 60.0)
                try:
                    self._app = self._build_app()
                except Exception as rebuild_exc:  # noqa: BLE001
                    logger.error(
                        "Telegram listener rebuild failed: %s", rebuild_exc
                    )
