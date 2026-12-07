"""
strategy/options_pricer.py
──────────────────────────
Fair value of Polymarket's crypto price markets from listed options (spec M2 + M3).

"Will the price of Bitcoin be above $K on <date>?" pays 1 if Binance's BTC/USDT
1-minute candle closing at 12:00 ET is above K: a European cash-or-nothing digital
call. The options venues price that probability, under the risk-neutral measure Q,
through the whole smile:

    P_Q(S_T > K) = -dC/dK = N(d2) - n(d2) * w'(k) / (2 sqrt(w))

with w(k) the total implied variance at log-moneyness k = ln(K/F) and F the
forward for T. Flat-vol N(d2) is not enough: on crypto the skew alone moves an
out-of-the-money digital by several cents, about the size of the edge sought.

The pipeline, per underlying:
  1. a forward for every listed expiry (the venue's own, or put-call parity),
  2. a raw-SVI smile per expiry fitted to OTM mid implied variances, with the
     no-arbitrage constraints (b >= 0, |rho| < 1, s > 0, minimum variance >= 0,
     Lee's wing bound b(1+|rho|) <= 2) and the butterfly check g(k) >= 0,
  3. total variance interpolated linearly in time between the two expiries
     around the market's own, at constant log-forward-moneyness,
  4. the digital above, and a bracket as the difference of two digitals,
  5. a Q -> P calibration in log-odds, the identity until shadow data fit it.

Nothing here does I/O. numpy only: scipy is not installed on the VM, and a
5-parameter Nelder-Mead is all a smile fit needs.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Iterable, Sequence

import numpy as np

YEAR_S: float = 365.0 * 86400.0

_SQRT2 = math.sqrt(2.0)
_SQRT2PI = math.sqrt(2.0 * math.pi)
_erfc = np.frompyfunc(math.erfc, 1, 1)


# ═══════════════════════════════════════════════════════════════════════════════
# Normal distribution and Black-76
# ═══════════════════════════════════════════════════════════════════════════════

def norm_cdf(x: float) -> float:
    return 0.5 * math.erfc(-x / _SQRT2)


def norm_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / _SQRT2PI


def _norm_cdf_vec(x: np.ndarray) -> np.ndarray:
    return 0.5 * _erfc(-np.asarray(x, dtype=float) / _SQRT2).astype(float)


def black76(F: float, K: float, w: float, call: bool = True) -> float:
    """
    Undiscounted Black-76 price of an option on the forward F, for total
    variance w = sigma^2 T. The digital's payoff is undiscounted too: a day's or
    a month's discount at stablecoin rates is below a tenth of a cent and is left
    to the capital-cost hurdle instead.
    """
    if F <= 0.0 or K <= 0.0:
        raise ValueError("forward and strike must be positive")
    if w <= 0.0:
        return max(F - K, 0.0) if call else max(K - F, 0.0)
    sw = math.sqrt(w)
    d1 = (math.log(F / K) + 0.5 * w) / sw
    d2 = d1 - sw
    if call:
        return F * norm_cdf(d1) - K * norm_cdf(d2)
    return K * norm_cdf(-d2) - F * norm_cdf(-d1)


def _black76_vec(F: np.ndarray, K: np.ndarray, w: np.ndarray, call: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        w = np.maximum(w, 1e-300)
        sw = np.sqrt(w)
        d1 = (np.log(F / K) + 0.5 * w) / sw
        d2 = d1 - sw
        c = F * _norm_cdf_vec(d1) - K * _norm_cdf_vec(d2)
        p = K * _norm_cdf_vec(-d2) - F * _norm_cdf_vec(-d1)
    return np.where(call, c, p)


def implied_total_variance(price: float, F: float, K: float, call: bool = True,
                           w_max: float = 25.0) -> "float | None":
    """
    The total variance that reproduces an undiscounted price, or None when the
    price is outside the no-arbitrage band (at or below intrinsic, or at or above
    the forward / strike bound): a stale quote, not a volatility.
    """
    got = implied_total_variance_many([price], [F], [K], [call], w_max=w_max)[0]
    return None if not math.isfinite(got) else float(got)


def implied_total_variance_many(prices: Sequence[float], F: Sequence[float],
                                K: Sequence[float], call: Sequence[bool],
                                w_max: float = 25.0, iters: int = 80) -> np.ndarray:
    """Vectorised bisection on sqrt(w); NaN where no variance fits."""
    price = np.asarray(prices, dtype=float)
    F = np.asarray(F, dtype=float)
    K = np.asarray(K, dtype=float)
    call = np.asarray(call, dtype=bool)
    intrinsic = np.where(call, np.maximum(F - K, 0.0), np.maximum(K - F, 0.0))
    upper = np.where(call, F, K)
    ok = (np.isfinite(price) & (F > 0) & (K > 0)
          & (price > intrinsic + 1e-12 * np.maximum(F, K)) & (price < upper))
    lo = np.zeros_like(price)
    hi = np.full_like(price, math.sqrt(w_max))
    top = _black76_vec(F, K, hi * hi, call)
    ok &= top >= price
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        val = _black76_vec(F, K, mid * mid, call)
        below = val < price
        lo = np.where(below, mid, lo)
        hi = np.where(below, hi, mid)
    out = (0.5 * (lo + hi)) ** 2
    return np.where(ok, out, np.nan)


# ═══════════════════════════════════════════════════════════════════════════════
# Forwards
# ═══════════════════════════════════════════════════════════════════════════════

def parity_forward(K: float, call_mid: float, put_mid: float, discount: float = 1.0) -> float:
    """Put-call parity: F = K + (C - P) / D, with undiscounted prices D = 1."""
    return K + (call_mid - put_mid) / discount


def interpolate_forward(t: float, points: Sequence[tuple[float, float]]) -> "float | None":
    """
    The forward at time t, log-linear in time between the two points around it.
    `points` are (time, forward) pairs, the first normally (now, spot). None past
    the last point: forwards are not extrapolated.
    """
    pts = sorted((float(a), float(b)) for a, b in points if b and b > 0)
    if not pts or t < pts[0][0] or t > pts[-1][0]:
        return None
    for (t0, f0), (t1, f1) in zip(pts, pts[1:]):
        if t0 <= t <= t1:
            if t1 == t0:
                return f1
            lam = (t - t0) / (t1 - t0)
            return math.exp(math.log(f0) + lam * (math.log(f1) - math.log(f0)))
    return pts[-1][1] if t == pts[-1][0] else None


# ═══════════════════════════════════════════════════════════════════════════════
# Raw SVI (Gatheral)
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class SVI:
    """w(k) = a + b (rho (k - m) + sqrt((k - m)^2 + s^2)), total implied variance."""
    a:   float
    b:   float
    rho: float
    m:   float
    s:   float

    def w(self, k):
        x = np.asarray(k, dtype=float) - self.m
        return self.a + self.b * (self.rho * x + np.sqrt(x * x + self.s * self.s))

    def dw(self, k):
        x = np.asarray(k, dtype=float) - self.m
        return self.b * (self.rho + x / np.sqrt(x * x + self.s * self.s))

    def d2w(self, k):
        x = np.asarray(k, dtype=float) - self.m
        r2 = x * x + self.s * self.s
        return self.b * self.s * self.s / (r2 * np.sqrt(r2))

    @property
    def min_variance(self) -> float:
        return self.a + self.b * self.s * math.sqrt(max(0.0, 1.0 - self.rho * self.rho))

    def violations(self) -> list[str]:
        """The parameter constraints this smile breaks, empty when it is admissible."""
        out = []
        if not all(math.isfinite(x) for x in (self.a, self.b, self.rho, self.m, self.s)):
            return ["non-finite parameter"]
        if self.b < 0.0:
            out.append("b < 0")
        if abs(self.rho) >= 1.0:
            out.append("|rho| >= 1")
        if self.s <= 0.0:
            out.append("s <= 0")
        if self.min_variance < 0.0:
            out.append("negative minimum variance")
        if self.b * (1.0 + abs(self.rho)) > 2.0 + 1e-12:
            out.append("Lee wing bound b(1+|rho|) > 2")
        return out

    def as_tuple(self) -> tuple[float, float, float, float, float]:
        return (self.a, self.b, self.rho, self.m, self.s)


def butterfly_g(svi: SVI, k) -> np.ndarray:
    """
    Gatheral-Jacquier's g(k); the risk-neutral density is g / sqrt(2 pi w) times
    exp(-d2^2 / 2), so g(k) >= 0 everywhere is exactly "C''(K) >= 0", no
    butterfly arbitrage.
    """
    k = np.asarray(k, dtype=float)
    w = svi.w(k)
    w1 = svi.dw(k)
    w2 = svi.d2w(k)
    with np.errstate(divide="ignore", invalid="ignore"):
        g = (1.0 - k * w1 / (2.0 * w)) ** 2 - 0.25 * w1 * w1 * (1.0 / w + 0.25) + 0.5 * w2
    return np.where(w > 0.0, g, -np.inf)


def butterfly_ok(svi: SVI, k_lo: float, k_hi: float, n: int = 201, tol: float = -1e-6) -> bool:
    """
    g(k) >= tol on a grid over [k_lo, k_hi]. The tolerance absorbs rounding: the
    refusals seen live on 2026-12-06 were g ~ -1e-7 at the far edge of the padded
    range, an implied density of order -1e-8 there, not an arbitrage. A real one
    (Vogt's smile in the tests) reaches -0.03.
    """
    grid = np.linspace(k_lo, k_hi, n)
    return bool(np.all(butterfly_g(svi, grid) >= tol))


def nelder_mead(f: Callable[[np.ndarray], float], x0: Sequence[float], step: Sequence[float],
                max_iter: int = 2000, xtol: float = 1e-9, ftol: float = 1e-15
                ) -> tuple[np.ndarray, float, int]:
    """
    Plain Nelder-Mead (reflection 1, expansion 2, contraction 0.5, shrink 0.5).
    Returns (x, f(x), iterations). Enough for five smooth parameters; scipy is
    not on the VM.
    """
    n = len(x0)
    simplex = [np.asarray(x0, dtype=float)]
    for i in range(n):
        x = np.asarray(x0, dtype=float).copy()
        x[i] += step[i]
        simplex.append(x)
    values = [f(x) for x in simplex]
    it = 0
    for it in range(1, max_iter + 1):
        order = np.argsort(values)
        simplex = [simplex[i] for i in order]
        values = [values[i] for i in order]
        spread_x = max(float(np.max(np.abs(x - simplex[0]))) for x in simplex[1:])
        if spread_x < xtol and abs(values[-1] - values[0]) < ftol:
            break
        centroid = np.mean(simplex[:-1], axis=0)
        worst = simplex[-1]
        xr = centroid + (centroid - worst)
        fr = f(xr)
        if fr < values[0]:
            xe = centroid + 2.0 * (centroid - worst)
            fe = f(xe)
            if fe < fr:
                simplex[-1], values[-1] = xe, fe
            else:
                simplex[-1], values[-1] = xr, fr
        elif fr < values[-2]:
            simplex[-1], values[-1] = xr, fr
        else:
            if fr < values[-1]:
                xc = centroid + 0.5 * (xr - centroid)
            else:
                xc = centroid + 0.5 * (worst - centroid)
            fc = f(xc)
            if fc < min(fr, values[-1]):
                simplex[-1], values[-1] = xc, fc
            else:
                best = simplex[0]
                simplex = [best] + [best + 0.5 * (x - best) for x in simplex[1:]]
                values = [values[0]] + [f(x) for x in simplex[1:]]
    i = int(np.argmin(values))
    return simplex[i], float(values[i]), it


_RHO_SCALE = 0.999
_S_FLOOR = 1e-4


def _sigmoid(x: float) -> float:
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-min(x, 700.0)))
    e = math.exp(max(x, -700.0))
    return e / (1.0 + e)


def _unpack(theta: Sequence[float]) -> SVI:
    """
    Unconstrained parameters -> an admissible raw SVI. rho = 0.999 tanh, b a
    sigmoid share of Lee's bound 2/(1+|rho|), s = floor + exp, and a placed so the
    minimum variance is exp(.) > 0: every point the optimiser visits satisfies
    the constraints, so none is a penalty to tune.
    """
    ta, tb, tr, tm, ts = (float(x) for x in theta)
    rho = _RHO_SCALE * math.tanh(tr)
    b = (2.0 / (1.0 + abs(rho))) * _sigmoid(tb)
    s = _S_FLOOR + math.exp(min(ts, 50.0))
    a = -b * s * math.sqrt(1.0 - rho * rho) + math.exp(min(ta, 50.0))
    return SVI(a=a, b=b, rho=rho, m=tm, s=s)


def _pack(svi: SVI) -> np.ndarray:
    rho = max(-0.998, min(0.998, svi.rho))
    tr = math.atanh(rho / _RHO_SCALE)
    bmax = 2.0 / (1.0 + abs(rho))
    frac = max(1e-9, min(1.0 - 1e-9, svi.b / bmax))
    tb = math.log(frac / (1.0 - frac))
    ts = math.log(max(svi.s - _S_FLOOR, 1e-8))
    ta = math.log(max(svi.a + svi.b * svi.s * math.sqrt(1.0 - rho * rho), 1e-12))
    return np.array([ta, tb, tr, svi.m, ts], dtype=float)


def _initial_guesses(k: np.ndarray, w: np.ndarray) -> list[SVI]:
    i0 = int(np.argmin(w))
    m0, wmin = float(k[i0]), float(w[i0])
    span = float(np.max(k) - np.min(k)) or 0.1

    def slope(mask: np.ndarray, sign: float) -> float:
        if mask.sum() < 1:
            return 0.0
        x = sign * (k[mask] - m0)
        y = w[mask] - wmin
        return max(float(np.sum(x * y) / max(np.sum(x * x), 1e-12)), 0.0)

    sl, sr = slope(k < m0, -1.0), slope(k > m0, 1.0)
    b0 = max(0.5 * (sl + sr), 1e-4)
    rho0 = max(-0.9, min(0.9, (sr - sl) / (sr + sl + 1e-12)))
    b0 = min(b0, 1.9 / (1.0 + abs(rho0)))
    out = []
    for s0 in (max(0.1 * span, 1e-3), max(0.3 * span, 3e-3), max(0.03 * span, 1e-3)):
        a0 = max(wmin - b0 * s0 * math.sqrt(1.0 - rho0 * rho0), 1e-8 - b0 * s0 * math.sqrt(1.0 - rho0 * rho0))
        out.append(SVI(a=a0, b=b0, rho=rho0, m=m0, s=s0))
    return out


@dataclass(frozen=True)
class SVIFit:
    svi:     "SVI | None"
    rmse_w:  float          # root mean square error in total variance
    n:       int
    ok:      bool
    reason:  str = ""


def fit_svi(k: Sequence[float], w: Sequence[float], weights: "Sequence[float] | None" = None,
            init: "SVI | None" = None, penalty: float = 1e4, max_iter: int = 2500) -> SVIFit:
    """
    Fit a raw SVI to total implied variances w at log-moneyness k.

    Weighted least squares on w / median(w) (scale-free, so one tolerance serves a
    one-day and a one-month smile), plus a penalty on negative g(k) over the
    quoted range and half its width again on each side. Several starts, the warm
    one first when `init` is given; the best admissible fit wins. A fit that
    still has butterfly arbitrage or breaks a constraint is returned with
    ok=False, never silently used.
    """
    k = np.asarray(k, dtype=float)
    w = np.asarray(w, dtype=float)
    wt = np.ones_like(w) if weights is None else np.asarray(weights, dtype=float)
    keep = np.isfinite(k) & np.isfinite(w) & (w > 0.0) & np.isfinite(wt) & (wt > 0.0)
    k, w, wt = k[keep], w[keep], wt[keep]
    n = int(k.size)
    if n < 5:
        return SVIFit(None, float("nan"), n, False, f"{n} usable quotes, 5 needed")
    wt = wt / float(np.mean(wt))
    scale = float(np.median(w))
    span = float(np.max(k) - np.min(k))
    pad = max(0.5 * span, 3.0 * math.sqrt(scale))
    k_lo, k_hi = float(np.min(k)) - pad, float(np.max(k)) + pad
    grid = np.linspace(k_lo, k_hi, 41)

    def objective(theta: np.ndarray, on: np.ndarray = grid, weight: float = penalty,
                  margin: float = 0.0) -> float:
        svi = _unpack(theta)
        r = (svi.w(k) - w) / scale
        val = float(np.sum(wt * r * r)) / n
        g = butterfly_g(svi, on)
        neg = np.minimum(g - margin, 0.0)
        neg = np.where(np.isfinite(neg), neg, -1e3)
        return val + weight * float(np.sum(neg * neg))

    starts = ([init] if init is not None and not init.violations() else []) + _initial_guesses(k, w)
    step = np.array([0.5, 0.5, 0.3, 0.1 * max(span, 0.02), 0.5])
    best: "tuple[float, SVI] | None" = None
    for i, s0 in enumerate(starts):
        x, fx, _ = nelder_mead(objective, _pack(s0), step,
                               max_iter=max_iter if i == 0 else max_iter // 2)
        x, fx, _ = nelder_mead(objective, x, step * 0.1, max_iter=max_iter // 2)
        if best is None or fx < best[0]:
            best = (fx, _unpack(x))
        if i == 0 and init is not None and fx < 1e-4:
            break   # the warm start is already a good fit; skip the cold ones
    assert best is not None
    svi = best[1]
    if not svi.violations() and not butterfly_ok(svi, k_lo, k_hi):
        # The coarse penalty sometimes keeps a small dip, nearly always in an
        # extrapolated wing (3% of jittered live fits on 2026-12-06, g ~ -1e-4
        # past the last quoted call). Push it out from the best fit, penalising
        # on the check's own grid, a thousand times harder, with a small margin.
        dense = np.linspace(k_lo, k_hi, 201)
        x, _, _ = nelder_mead(lambda th: objective(th, dense, 1e3 * penalty, 1e-5),
                              _pack(svi), step * 0.1, max_iter=max_iter)
        svi = _unpack(x)
    rmse = float(np.sqrt(np.mean((svi.w(k) - w) ** 2)))
    bad = svi.violations()
    if bad:
        return SVIFit(svi, rmse, n, False, "; ".join(bad))
    if not butterfly_ok(svi, k_lo, k_hi):
        return SVIFit(svi, rmse, n, False, "butterfly arbitrage (g(k) < 0)")
    return SVIFit(svi, rmse, n, True)


# ═══════════════════════════════════════════════════════════════════════════════
# Digitals
# ═══════════════════════════════════════════════════════════════════════════════

def prob_above_from_w(k: float, w: float, dw: float) -> float:
    """
    P_Q(S_T > K) from the smile at k = ln(K/F): the flat-vol N(d2) corrected by
    the skew, -n(d2) w'(k) / (2 sqrt(w)). Equivalent to the spec's
    N(d2) - F n(d1) sqrt(T) dsigma/dK, since F n(d1) = K n(d2).
    """
    if w <= 0.0:
        return 1.0 if k < 0.0 else 0.0
    sw = math.sqrt(w)
    d2 = -k / sw - 0.5 * sw
    p = norm_cdf(d2) - norm_pdf(d2) * dw / (2.0 * sw)
    return min(1.0, max(0.0, p))


def prob_above_fd(F: float, K: float, w_of_k: Callable[[float], float], rel_eps: float = 1e-4) -> float:
    """
    The same probability as a tight call spread on the smile, (C(K-e) - C(K+e)) / 2e.
    Model-free given the smile: the unit-test cross-check of prob_above_from_w.
    """
    eps = K * rel_eps

    def call(x: float) -> float:
        return black76(F, x, float(w_of_k(math.log(x / F))), call=True)

    return (call(K - eps) - call(K + eps)) / (2.0 * eps)


# ═══════════════════════════════════════════════════════════════════════════════
# The surface
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class Slice:
    """One expiry's smile. Forward in the market's settlement currency (USDT)."""
    expiry_ts: float
    forward:   float
    svi:       SVI
    n_quotes:  int = 0
    rmse_iv:   float = float("nan")


class Surface:
    """
    An underlying's smiles at one moment (`built_ts`), ready to price any strike
    at any time between now and the last expiry.

    Time interpolation is in total variance at constant log-forward-moneyness,
    never in volatility, which is what keeps it calendar-arbitrage-free when the
    slices are. Before the first expiry the first slice's implied volatility is
    held flat. Past the last expiry there is no price.
    """

    def __init__(self, coin: str, slices: Iterable[Slice], spot: float, built_ts: float):
        self.coin = coin
        self.slices = sorted(slices, key=lambda s: s.expiry_ts)
        self.spot = float(spot)
        self.built_ts = float(built_ts)

    # ── forwards ──────────────────────────────────────────────────────────────
    def forward(self, t_ts: float) -> "float | None":
        pts = [(self.built_ts, self.spot)] + [(s.expiry_ts, s.forward) for s in self.slices]
        return interpolate_forward(t_ts, pts)

    def basis_pct(self, t_ts: float) -> "float | None":
        f = self.forward(t_ts)
        return None if f is None else (f - self.spot) / self.spot

    def rescaled(self, spot: float, now_ts: float) -> "Surface":
        """
        The same smiles in moneyness under a new spot, a moment later: forwards
        scale with the spot (sticky moneyness), and each slice keeps its implied
        volatility while its remaining variance shrinks with the time left.
        """
        ratio = float(spot) / self.spot
        out = []
        for s in self.slices:
            t_then = s.expiry_ts - self.built_ts
            t_now = s.expiry_ts - now_ts
            if t_now <= 0.0:
                continue
            f = t_now / t_then if t_then > 0 else 1.0
            svi = SVI(a=s.svi.a * f, b=s.svi.b * f, rho=s.svi.rho, m=s.svi.m, s=s.svi.s)
            out.append(Slice(s.expiry_ts, s.forward * ratio, svi, s.n_quotes, s.rmse_iv))
        return Surface(self.coin, out, spot, now_ts)

    # ── variance ──────────────────────────────────────────────────────────────
    def variance(self, k: float, t_ts: float) -> "tuple[float, float] | None":
        """(w, dw/dk) at log-moneyness k for an expiry at t_ts, or None."""
        if not self.slices:
            return None
        T = (t_ts - self.built_ts) / YEAR_S
        if T <= 0.0:
            return None
        Ts = [(s.expiry_ts - self.built_ts) / YEAR_S for s in self.slices]
        first = self.slices[0]
        if T <= Ts[0]:
            lam = T / Ts[0]
            return (lam * float(first.svi.w(k)), lam * float(first.svi.dw(k)))
        if T > Ts[-1] + 1e-12:
            return None
        for i in range(len(Ts) - 1):
            if Ts[i] <= T <= Ts[i + 1]:
                lo, hi = self.slices[i].svi, self.slices[i + 1].svi
                lam = (T - Ts[i]) / (Ts[i + 1] - Ts[i]) if Ts[i + 1] > Ts[i] else 0.0
                w = (1 - lam) * float(lo.w(k)) + lam * float(hi.w(k))
                dw = (1 - lam) * float(lo.dw(k)) + lam * float(hi.dw(k))
                return (w, dw)
        last = self.slices[-1].svi
        return (float(last.w(k)), float(last.dw(k)))

    def atm_iv(self, t_ts: float) -> "float | None":
        got = self.variance(0.0, t_ts)
        T = (t_ts - self.built_ts) / YEAR_S
        if got is None or T <= 0 or got[0] <= 0:
            return None
        return math.sqrt(got[0] / T)

    # ── probabilities ─────────────────────────────────────────────────────────
    def prob_above(self, K: float, t_ts: float) -> "float | None":
        """P_Q(S_T > K) for the market's own expiry t_ts (epoch seconds)."""
        F = self.forward(t_ts)
        if F is None or K <= 0:
            return None
        k = math.log(K / F)
        got = self.variance(k, t_ts)
        if got is None:
            return None
        return prob_above_from_w(k, got[0], got[1])

    def prob_between(self, lo: "float | None", hi: "float | None", t_ts: float) -> "float | None":
        """
        P_Q(lo <= S_T < hi). lo None is "below hi", hi None is "at or above lo".
        A point has no mass, so which side of a bracket owns its edge does not
        change the number.
        """
        p_lo = 1.0 if lo is None else self.prob_above(lo, t_ts)
        p_hi = 0.0 if hi is None else self.prob_above(hi, t_ts)
        if p_lo is None or p_hi is None:
            return None
        return min(1.0, max(0.0, p_lo - p_hi))

    def calendar_violations(self, ks: Sequence[float] = tuple(np.linspace(-0.5, 0.5, 41)),
                            tol: float = 1e-9) -> list[tuple[float, float]]:
        """(expiry_ts, k) where a later slice has less total variance than an earlier one."""
        out = []
        for a, b in zip(self.slices, self.slices[1:]):
            wa = a.svi.w(np.asarray(ks))
            wb = b.svi.w(np.asarray(ks))
            for k_, x, y in zip(ks, wa, wb):
                if y < x - tol:
                    out.append((b.expiry_ts, float(k_)))
                    break
        return out


# ═══════════════════════════════════════════════════════════════════════════════
# Building a surface from quotes
# ═══════════════════════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class SliceReport:
    expiry_ts: float
    n_quotes:  int
    ok:        bool
    reason:    str
    atm_iv:    "float | None"
    rmse_iv:   "float | None"
    venues:    dict          # venue -> its own ATM IV (mid), for the cross-venue guard


def iv_spread_limit(days: float, base: float = 0.08, ref_days: float = 7.0, cap: float = 0.30) -> float:
    """
    The widest bid-ask spread, in implied vol, a quote may have to enter a fit.
    An option's price spread is about the same few ticks at every expiry while its
    vega grows with sqrt(T), so the same book is wider in vol the shorter it is:
    `base` from `ref_days` out, growing as sqrt(ref_days / days) inside, up to
    `cap`. Measured 2026-12-06: Deribit BTC near the money was 9 vol points wide
    at 0.7 days and 2-4 at 5-19 days. The quotes stay weighted by 1/spread, so a
    wide one counts for little either way; in probability terms (dP/dvol grows
    with sqrt(T) too) the cut is about the same at every expiry.
    """
    if days <= 0.0:
        return min(cap, base)
    return min(cap, base * math.sqrt(max(ref_days / days, 1.0)))


def _venue_atm_iv(points: list[tuple[float, float]]) -> "float | None":
    """A venue's ATM implied volatility: linear between the two quotes around k = 0."""
    if not points:
        return None
    pts = sorted(points)
    below = [p for p in pts if p[0] <= 0.0]
    above = [p for p in pts if p[0] >= 0.0]
    if below and above:
        (k0, v0), (k1, v1) = below[-1], above[0]
        if k1 == k0:
            return v0
        if k1 - k0 > 0.15:
            return None
        return v0 + (0.0 - k0) / (k1 - k0) * (v1 - v0)
    return None


def build_surface(coin: str, quotes: Iterable, spot: float, now_ts: float,
                  fit_venues: Sequence[str], max_days: float = 35.0,
                  max_iv_spread: float = 0.08, venue_ratio: "dict[str, float] | None" = None,
                  previous: "Surface | None" = None
                  ) -> "tuple[Surface, list[SliceReport]]":
    """
    Fit one smile per expiry from normalised quotes (objects with venue,
    expiry_ts, strike, call, bid_iv, ask_iv, forward; see core.options_feed).

    Only OTM, two-sided quotes with an IV spread up to `max_iv_spread` (at a week
    or more; wider inside a week, see iv_spread_limit) enter the fit, weighted by
    the inverse spread: puts below the forward and calls at or
    above it, the liquid wing of each strike. `fit_venues` are pooled into the fit
    (Deribit alone for BTC/ETH; the venues that quote at all for SOL/XRP); every
    venue's own ATM IV is reported so the caller can refuse an expiry on which
    the venues disagree.

    Forwards are converted to the settlement currency with `venue_ratio`
    (Binance BTCUSDT spot over the venue's own index), since the market settles
    on Binance's USDT price and not on a USD index.
    """
    by_exp: dict[float, list] = {}
    for q in quotes:
        T = (q.expiry_ts - now_ts) / YEAR_S
        if T <= 0 or T * 365.0 > max_days:
            continue
        by_exp.setdefault(q.expiry_ts, []).append(q)
    ratio = venue_ratio or {}
    prev = {s.expiry_ts: s.svi for s in (previous.slices if previous else [])}
    slices: list[Slice] = []
    reports: list[SliceReport] = []
    for exp in sorted(by_exp):
        T = (exp - now_ts) / YEAR_S
        rows = by_exp[exp]
        fwd = _slice_forward(rows, fit_venues, ratio)
        if fwd is None:
            reports.append(SliceReport(exp, 0, False, "no forward", None, None, {}))
            continue
        ks, ws, wts = [], [], []
        venue_pts: dict[str, list[tuple[float, float]]] = {}
        limit = iv_spread_limit(T * 365.0, max_iv_spread)
        for q in rows:
            if q.bid_iv is None or q.ask_iv is None or q.bid_iv <= 0 or q.ask_iv <= 0:
                continue
            spread = q.ask_iv - q.bid_iv
            if spread < 0 or spread > limit:
                continue
            otm = (q.call and q.strike >= fwd) or ((not q.call) and q.strike < fwd)
            if not otm:
                continue
            k = math.log(q.strike / fwd)
            mid = 0.5 * (q.bid_iv + q.ask_iv)
            venue_pts.setdefault(q.venue, []).append((k, mid))
            if q.venue in fit_venues:
                ks.append(k)
                ws.append(mid * mid * T)
                wts.append(1.0 / max(spread, 0.005))
        venues_atm = {v: _venue_atm_iv(p) for v, p in venue_pts.items()}
        fit = fit_svi(ks, ws, wts, init=prev.get(exp))
        if not fit.ok or fit.svi is None:
            reports.append(SliceReport(exp, fit.n, False, fit.reason, None, None, venues_atm))
            continue
        atm = math.sqrt(max(float(fit.svi.w(0.0)), 0.0) / T)
        iv_model = np.sqrt(np.maximum(fit.svi.w(np.asarray(ks)), 0.0) / T)
        iv_data = np.sqrt(np.asarray(ws) / T)
        rmse_iv = float(np.sqrt(np.mean((iv_model - iv_data) ** 2)))
        slices.append(Slice(exp, fwd, fit.svi, fit.n, rmse_iv))
        reports.append(SliceReport(exp, fit.n, True, "", atm, rmse_iv, venues_atm))
    return Surface(coin, slices, spot, now_ts), reports


def _slice_forward(rows: list, fit_venues: Sequence[str], ratio: dict) -> "float | None":
    """The expiry's forward in settlement currency: the first fit venue that has one."""
    for venue in fit_venues:
        fs = [q.forward for q in rows if q.venue == venue and q.forward and q.forward > 0]
        if fs:
            return float(np.median(fs)) * float(ratio.get(venue, 1.0))
    fs = [(q.venue, q.forward) for q in rows if q.forward and q.forward > 0]
    if fs:
        v, f = fs[0]
        return float(f) * float(ratio.get(v, 1.0))
    return None


# ═══════════════════════════════════════════════════════════════════════════════
# Q -> P calibration (M3)
# ═══════════════════════════════════════════════════════════════════════════════

def logit(p: float) -> float:
    p = min(1.0 - 1e-6, max(1e-6, float(p)))
    return math.log(p / (1.0 - p))


def logistic(x: float) -> float:
    return _sigmoid(x)


@dataclass(frozen=True)
class Calibration:
    """
    logit(P_cal) = alpha + beta logit(P_Q) + gamma VRP, VRP = IV_ATM - RV_7d.
    The default is the identity: until the shadow phase has resolved enough
    markets to fit it, P_cal = P_Q and the edge thresholds carry the safety margin.
    """
    alpha: float = 0.0
    beta:  float = 1.0
    gamma: float = 0.0
    n:     int = 0

    def apply(self, p_q: float, vrp: float = 0.0) -> float:
        if self.n == 0:
            return float(p_q)
        return logistic(self.alpha + self.beta * logit(p_q) + self.gamma * vrp)


def fit_calibration(p_q: Sequence[float], vrp: Sequence[float], outcome: Sequence[int],
                    ridge: float = 1e-2, iters: int = 50) -> Calibration:
    """
    Logistic regression of the outcome on (1, logit P_Q, VRP) by Newton-Raphson,
    with a ridge pulling toward the identity (0, 1, 0) so a small sample cannot
    swing it far.
    """
    x1 = np.array([logit(p) for p in p_q], dtype=float)
    x2 = np.asarray(vrp, dtype=float)
    y = np.asarray(outcome, dtype=float)
    X = np.column_stack([np.ones_like(x1), x1, x2])
    prior = np.array([0.0, 1.0, 0.0])
    theta = prior.copy()
    for _ in range(iters):
        z = X @ theta
        p = 1.0 / (1.0 + np.exp(-z))
        grad = X.T @ (p - y) + 2.0 * ridge * (theta - prior)
        hess = (X.T * (p * (1.0 - p))) @ X + 2.0 * ridge * np.eye(3)
        step = np.linalg.solve(hess, grad)
        theta = theta - step
        if float(np.max(np.abs(step))) < 1e-10:
            break
    return Calibration(float(theta[0]), float(theta[1]), float(theta[2]), int(y.size))


def brier(p: Sequence[float], outcome: Sequence[int]) -> float:
    p = np.asarray(p, dtype=float)
    y = np.asarray(outcome, dtype=float)
    return float(np.mean((p - y) ** 2)) if p.size else float("nan")
