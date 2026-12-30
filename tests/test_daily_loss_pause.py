"""
DAILY_LOSS_ACTION=pause: at the daily loss limit nothing new is bought for 24 hours,
and the bot runs on, so what is held is still sold and settled.

On 2026-12-25 the limit halted the whole bot instead: a position was left without
exits, and nothing started the bot again.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import json
from types import SimpleNamespace

import pytest

import risk.circuit_breaker as cb
from risk.circuit_breaker import ArbOrderIntent, CircuitBreaker, CircuitBreakerTripped

T0 = dt.datetime(2026, 12, 25, 13, 2, tzinfo=dt.timezone.utc)
DAY = dt.timedelta(hours=24)


class _Clock:
    def __init__(self):
        self.now = T0

    def forward(self, **kw):
        self.now += dt.timedelta(**kw)


@pytest.fixture
def clock(monkeypatch):
    c = _Clock()

    class At(dt.datetime):
        @classmethod
        def now(cls, tz=None):  # noqa: ARG003
            return c.now

    monkeypatch.setattr(cb, "datetime",
                        SimpleNamespace(datetime=At, timedelta=dt.timedelta, timezone=dt.timezone))
    monkeypatch.setattr(cb, "DAILY_LOSS_ACTION", "pause")
    monkeypatch.setattr(cb, "DAILY_LOSS_LIMIT", -15.0)
    return c


def _breaker() -> CircuitBreaker:
    return CircuitBreaker(starting_balance=500.0)


def _intent(cost=1.0) -> ArbOrderIntent:
    return ArbOrderIntent("0xc", "y", "n", 0.49, 0.49, 1.0, cost)


def _state() -> dict:
    with open(cb._DAILY_STATE_PATH, encoding="utf-8") as f:
        return json.load(f)


# ── the switch ────────────────────────────────────────────────────────────────

def test_the_switch_defaults_to_halt_and_refuses_what_it_does_not_know(monkeypatch):
    monkeypatch.delenv("DAILY_LOSS_ACTION", raising=False)
    assert cb._daily_loss_action_from_env() == "halt"
    monkeypatch.setenv("DAILY_LOSS_ACTION", " Pause ")
    assert cb._daily_loss_action_from_env() == "pause"
    monkeypatch.setenv("DAILY_LOSS_ACTION", "sleep")
    with pytest.raises(ValueError):
        cb._daily_loss_action_from_env()


def test_on_halt_the_limit_raises_and_nothing_is_paused(clock, monkeypatch):
    monkeypatch.setattr(cb, "DAILY_LOSS_ACTION", "halt")
    b = _breaker()
    with pytest.raises(CircuitBreakerTripped):
        b.book_pnl(-15.5)
    with pytest.raises(CircuitBreakerTripped):
        b.check_arb(_intent())
    assert b.paused_until() is None and b.status_dict()["paused_until"] is None


# ── the pause ─────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("book", [
    lambda b: b.book_pnl(-15.5),
    lambda b: b.on_fill(-15.5),
    lambda b: b.on_cross_close(-15.5, 1.0),
], ids=["book_pnl", "on_fill", "on_cross_close"])
def test_the_limit_stops_the_buying_for_a_day_and_raises_nothing(clock, book):
    b = _breaker()
    assert b.paused_until() is None and b.check_arb(_intent()) and b.check_cross(1.0)
    book(b)
    assert b.paused_until() == T0 + DAY
    assert b.check_arb(_intent()) is False and "daily loss limit" in b.last_block_reason
    assert b.check_cross(1.0) is False
    assert b.status_dict()["paused_until"] == "2026-12-26 13:02 UTC"


def test_neither_a_gain_nor_a_further_loss_moves_its_end(clock):
    b = _breaker()
    b.book_pnl(-15.5)
    clock.forward(hours=2)
    b.book_pnl(5.0)                                     # the day is above its limit again
    assert b.paused_until() == T0 + DAY
    b.book_pnl(-9.0)                                    # and through it once more
    assert b.paused_until() == T0 + DAY


def test_it_outlasts_the_days_window_and_then_ends(clock):
    b = _breaker()
    clock.forward(hours=20)
    b.book_pnl(-15.5)
    clock.forward(hours=5)                              # a new window: the loss is gone, the pause is not
    assert b.check_arb(_intent()) is False
    assert b.status_dict()["daily_pnl"] == 0.0
    assert _state()["paused_until"] == (T0 + dt.timedelta(hours=44)).isoformat()
    clock.forward(hours=19)
    assert b.paused_until() is None and b.check_arb(_intent()) is True
    assert "paused_until" not in _state()


def test_a_second_bad_day_inside_the_pause_starts_another(clock):
    b = _breaker()
    clock.forward(hours=20)
    b.book_pnl(-15.5)
    clock.forward(hours=5)
    b.book_pnl(-16.0)                                   # exits of what was held, in the new window
    assert b.paused_until() == T0 + dt.timedelta(hours=44)
    clock.forward(hours=19)
    assert b.paused_until() == T0 + dt.timedelta(hours=44) + DAY


def test_a_restart_does_not_lose_it(clock):
    _breaker().book_pnl(-15.5)
    clock.forward(hours=1)
    again = _breaker()
    assert again.paused_until() == T0 + DAY and again.check_cross(1.0) is False


@pytest.mark.parametrize("age, want", [(dt.timedelta(hours=3), T0 + DAY), (dt.timedelta(days=5), None)])
def test_a_state_file_from_before_the_pause_existed(clock, age, want):
    with open(cb._DAILY_STATE_PATH, "w", encoding="utf-8") as f:
        json.dump({"window_start": (T0 - age).isoformat(), "daily_pnl": -16.62}, f)
    assert _breaker().paused_until() == want


# ── telling the owner ─────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_the_owner_hears_of_its_start_and_of_its_end_once_each(monkeypatch):
    import main

    until = "2026-12-26 13:02 UTC"
    seen = [None, until, until, until, None, None]
    done = asyncio.Event()

    class Breaker:
        def status_dict(self):
            if len(seen) == 1:
                done.set()
            return {"starting_balance": 45.0, "session_pnl": -15.5, "daily_pnl": -15.5,
                    "daily_loss_limit": -15.0, "paused_until": seen.pop(0) if len(seen) > 1 else seen[0]}

    sent = []

    class Notifier:
        async def notify(self, text, *, kind=None):
            sent.append((kind, text))

    monkeypatch.setattr(main, "HEARTBEAT_INTERVAL", 0.0)
    task = asyncio.create_task(main.heartbeat_loop(Breaker(), Notifier(), SimpleNamespace(active_count=0)))
    await asyncio.wait_for(done.wait(), timeout=5.0)
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)
    assert [k for k, _ in sent] == ["critical", "critical"]
    assert "-15.50 USDC" in sent[0][1] and until in sent[0][1]
    assert "OVER" in sent[1][1]
