"""The options fair-value math (strategy/options_pricer.py), spec Phase 0 gate."""

from __future__ import annotations

import math
import random
from types import SimpleNamespace

import numpy as np
import pytest

from strategy.options_pricer import (
    SVI, YEAR_S, Calibration, Slice, Surface, black76, brier, build_surface, butterfly_g,
    butterfly_ok, fit_calibration, fit_svi, implied_total_variance, implied_total_variance_many,
    interpolate_forward, iv_spread_limit, norm_cdf, parity_forward, prob_above_fd, prob_above_from_w,
)

NOW = 1_796_500_000.0
DAY = 86400.0
SKEWED = SVI(a=0.0015, b=0.02, rho=-0.35, m=0.005, s=0.04)


# ── Black-76 and implied variance ─────────────────────────────────────────────

def test_put_call_parity_holds_for_black76():
    F, K, w = 46000.0, 48000.0, 0.004
    assert black76(F, K, w, True) - black76(F, K, w, False) == pytest.approx(F - K, abs=1e-8)
    assert parity_forward(K, black76(F, K, w, True), black76(F, K, w, False)) == pytest.approx(F)


@pytest.mark.parametrize("F,K,w,call", [
    (46000.0, 50000.0, 0.003, True), (46000.0, 40000.0, 0.01, False),
    (1420.0, 1420.0, 0.0005, True), (0.77, 0.9, 0.02, True), (60.9, 50.0, 0.004, False),
])
def test_implied_total_variance_round_trips(F, K, w, call):
    price = black76(F, K, w, call)
    assert implied_total_variance(price, F, K, call) == pytest.approx(w, rel=1e-7)


def test_a_price_outside_the_no_arbitrage_band_has_no_volatility():
    F, K = 46000.0, 40000.0
    assert implied_total_variance(5999.0, F, K, True) is None        # under intrinsic
    assert implied_total_variance(46000.0, F, K, True) is None       # at the forward bound
    got = implied_total_variance_many([np.nan, 1.0], [F, F], [K, 50000.0], [True, True])
    assert math.isnan(got[0]) and math.isfinite(got[1])


# ── Digitals ──────────────────────────────────────────────────────────────────

def test_a_flat_smile_gives_the_black_scholes_digital():
    F, K, w = 46000.0, 48000.0, 0.003
    k = math.log(K / F)
    d2 = -k / math.sqrt(w) - 0.5 * math.sqrt(w)
    assert prob_above_from_w(k, w, 0.0) == pytest.approx(norm_cdf(d2), abs=1e-15)


@pytest.mark.parametrize("K", [38000.0, 44000.0, 46000.0, 47500.0, 50000.0, 54000.0])
def test_the_analytic_digital_matches_a_tight_call_spread(K):
    """The spec's unit test: Breeden-Litzenberger in closed form = finite difference, < 1e-4."""
    F = 46000.0
    k = math.log(K / F)
    analytic = prob_above_from_w(k, float(SKEWED.w(k)), float(SKEWED.dw(k)))
    fd = prob_above_fd(F, K, lambda x: float(SKEWED.w(x)))
    assert analytic == pytest.approx(fd, abs=1e-4)
    assert abs(analytic - fd) < 1e-6


def test_the_skew_moves_an_otm_digital_away_from_flat_n_d2():
    """Why flat-vol Black-Scholes is forbidden: on a skewed smile the two differ materially."""
    F, K = 46000.0, 42000.0
    k = math.log(K / F)
    w = float(SKEWED.w(k))
    with_skew = prob_above_from_w(k, w, float(SKEWED.dw(k)))
    flat = prob_above_from_w(k, w, 0.0)
    assert abs(with_skew - flat) > 0.005


# ── SVI ───────────────────────────────────────────────────────────────────────

def test_svi_constraints_are_reported():
    assert SKEWED.violations() == []
    assert "b < 0" in SVI(0.01, -0.1, 0.0, 0.0, 0.1).violations()
    assert "|rho| >= 1" in SVI(0.01, 0.1, 1.0, 0.0, 0.1).violations()
    assert "s <= 0" in SVI(0.01, 0.1, 0.0, 0.0, 0.0).violations()
    assert "negative minimum variance" in SVI(-0.05, 0.1, 0.0, 0.0, 0.1).violations()
    assert any("Lee" in v for v in SVI(0.01, 1.8, 0.5, 0.0, 0.1).violations())


def test_the_butterfly_check_catches_a_negative_density():
    # Vogt's well-known raw SVI with butterfly arbitrage.
    bad = SVI(a=-0.0410, b=0.1331, rho=0.3060, m=0.3586, s=0.4153)
    assert bad.violations() == []
    assert not butterfly_ok(bad, -1.5, 1.5)
    assert butterfly_ok(SKEWED, -1.5, 1.5)
    assert float(np.min(butterfly_g(SKEWED, np.linspace(-1, 1, 101)))) > 0


def test_fit_svi_recovers_a_known_smile():
    k = np.linspace(-0.25, 0.25, 25)
    fit = fit_svi(k, SKEWED.w(k))
    assert fit.ok, fit.reason
    grid = np.linspace(-0.25, 0.25, 101)
    assert float(np.max(np.abs(fit.svi.w(grid) - SKEWED.w(grid)))) < 2e-5
    for K in (40000.0, 46000.0, 52000.0):
        x = math.log(K / 46000.0)
        p_fit = prob_above_from_w(x, float(fit.svi.w(x)), float(fit.svi.dw(x)))
        p_true = prob_above_from_w(x, float(SKEWED.w(x)), float(SKEWED.dw(x)))
        assert p_fit == pytest.approx(p_true, abs=2e-3)


def test_fit_svi_with_noise_stays_admissible():
    rng = np.random.default_rng(7)
    k = np.linspace(-0.3, 0.2, 30)
    w = SKEWED.w(k) * (1.0 + 0.02 * rng.standard_normal(k.size))
    fit = fit_svi(k, w)
    assert fit.ok, fit.reason
    assert fit.svi.violations() == []
    assert butterfly_ok(fit.svi, -0.6, 0.5)


# BTC, Deribit, the 8 December expiry as quoted on 2026-12-06 (mids jittered inside
# their spreads): the coarse penalty's best fit kept a dip of g ~ -5e-5 past the
# last call. It must come out repaired, not refused and not worse.
_LIVE_DAYS = 1.722
_LIVE_K = [-0.27809, -0.19586, -0.16988, -0.14456, -0.11987, -0.10775, -0.09577, -0.08394,
           -0.07224, -0.06068, -0.04925, -0.03795, -0.02678, -0.01573, -0.0048, 0.00601, 0.01671,
           0.02729, 0.03776, 0.04812, 0.05838, 0.06853, 0.07858, 0.08853, 0.09838, 0.10814,
           0.1178, 0.12737, 0.13685, 0.14624, 0.15554, 0.19191]
_LIVE_IV = [2.0629, 1.8268, 1.7047, 1.6455, 1.5821, 1.5457, 1.4863, 1.4531, 1.4147, 1.3863,
            1.3459, 1.3162, 1.266, 1.2437, 1.215, 1.212, 1.1807, 1.1459, 1.1428, 1.1103, 1.0954,
            1.0996, 1.1124, 1.0936, 1.0754, 1.0833, 1.0948, 1.1262, 1.0822, 1.113, 1.1788, 1.3199]
_LIVE_WT = [12.1, 10.4, 15.0, 16.3, 14.1, 15.5, 11.3, 18.7, 20.1, 14.5, 23.3, 24.7, 17.3, 26.8,
            18.2, 27.4, 18.0, 26.0, 16.4, 15.2, 20.7, 18.5, 10.8, 20.0, 19.9, 16.8, 17.1, 14.1,
            26.4, 11.8, 8.1, 6.7]


def test_a_live_smile_with_a_wing_dip_is_repaired_not_refused():
    T = _LIVE_DAYS / 365.0
    k = np.array(_LIVE_K)
    iv = np.array(_LIVE_IV)
    fit = fit_svi(k, iv * iv * T, _LIVE_WT)
    assert fit.ok, fit.reason
    pad = max(0.5 * float(k.max() - k.min()), 3.0 * math.sqrt(float(np.median(iv * iv * T))))
    g = butterfly_g(fit.svi, np.linspace(k.min() - pad, k.max() + pad, 2001))
    assert float(np.min(g)) > -1e-6
    model = np.sqrt(fit.svi.w(k) / T)
    assert float(np.sqrt(np.mean((model - iv) ** 2))) < 0.02


def test_the_spread_cut_widens_inside_a_week():
    assert iv_spread_limit(14.0) == pytest.approx(0.08)
    assert iv_spread_limit(7.0) == pytest.approx(0.08)
    assert iv_spread_limit(1.75) == pytest.approx(0.16)
    assert iv_spread_limit(0.1) == pytest.approx(0.30)


def test_a_next_day_slice_quoted_wide_in_vol_still_fits():
    # 0.7 days out, every strike 14 vol points wide: under a flat 8-point cut
    # nothing would enter; the sqrt(T) cut keeps them (weighted by 1/spread).
    exp, F = NOW + 0.7 * DAY, 46000.0
    T = 0.7 * DAY / YEAR_S
    truth = SVI(0.0004, 0.008, -0.3, 0.0, 0.02)
    quotes = []
    for K in np.arange(42000.0, 50001.0, 500.0):
        iv = math.sqrt(float(truth.w(math.log(K / F))) / T)
        quotes.append(SimpleNamespace(venue="deribit", expiry_ts=exp, strike=float(K), call=K >= F,
                                      bid_iv=iv - 0.07, ask_iv=iv + 0.07, forward=F))
    surf, (rep,) = build_surface("BTC", quotes, spot=F, now_ts=NOW, fit_venues=("deribit",))
    assert rep.ok, rep.reason
    assert surf.prob_above(47000.0, exp) == pytest.approx(
        Surface("BTC", [Slice(exp, F, truth)], F, NOW).prob_above(47000.0, exp), abs=0.003)


def test_fit_svi_needs_five_quotes():
    fit = fit_svi([0.0, 0.1, -0.1, 0.05], [0.002, 0.003, 0.003, 0.0025])
    assert not fit.ok and fit.svi is None


def test_a_warm_start_reaches_the_same_fit():
    k = np.linspace(-0.25, 0.25, 25)
    cold = fit_svi(k, SKEWED.w(k))
    warm = fit_svi(k, SKEWED.w(k), init=cold.svi)
    grid = np.linspace(-0.25, 0.25, 51)
    assert float(np.max(np.abs(warm.svi.w(grid) - cold.svi.w(grid)))) < 2e-5


# ── Forwards and the surface ──────────────────────────────────────────────────

def test_forwards_interpolate_log_linearly_and_never_extrapolate():
    pts = [(0.0, 100.0), (10.0, 110.0)]
    assert interpolate_forward(5.0, pts) == pytest.approx(math.sqrt(100.0 * 110.0))
    assert interpolate_forward(11.0, pts) is None
    assert interpolate_forward(-1.0, pts) is None


def _surface(spot=46000.0, fwd_basis=0.0) -> Surface:
    s1 = Slice(NOW + 1 * DAY, spot * (1 + fwd_basis / 2), SVI(0.0008, 0.01, -0.3, 0.0, 0.03))
    s2 = Slice(NOW + 3 * DAY, spot * (1 + fwd_basis), SVI(0.0024, 0.02, -0.3, 0.0, 0.04))
    return Surface("BTC", [s2, s1], spot, NOW)


def test_total_variance_is_interpolated_in_time_not_volatility():
    surf = _surface()
    lo, hi = surf.slices
    w_mid, _ = surf.variance(0.0, NOW + 2 * DAY)
    assert w_mid == pytest.approx(0.5 * (float(lo.svi.w(0.0)) + float(hi.svi.w(0.0))))
    # Monotone in T for every k when the slices are calendar-free.
    for k in (-0.1, 0.0, 0.08):
        ws = [surf.variance(k, NOW + t * DAY)[0] for t in (0.25, 0.5, 1.0, 1.5, 2.0, 3.0)]
        assert ws == sorted(ws)
    # Before the first expiry the first slice's volatility is held flat.
    w_q, _ = surf.variance(0.0, NOW + 0.25 * DAY)
    assert w_q == pytest.approx(0.25 * float(lo.svi.w(0.0)))
    assert surf.variance(0.0, NOW + 4 * DAY) is None
    assert surf.calendar_violations() == []


def test_calendar_arbitrage_is_flagged():
    s1 = Slice(NOW + DAY, 46000.0, SVI(0.004, 0.02, -0.3, 0.0, 0.04))
    s2 = Slice(NOW + 2 * DAY, 46000.0, SVI(0.001, 0.02, -0.3, 0.0, 0.04))
    assert Surface("BTC", [s1, s2], 46000.0, NOW).calendar_violations()


def test_the_pricer_uses_the_forward_not_the_spot():
    """Spec pitfall 2: a 2% contango moves an ATM digital by several points."""
    flat, contango = _surface(), _surface(fwd_basis=0.02)
    t = NOW + 3 * DAY
    assert contango.basis_pct(t) == pytest.approx(0.02)
    gap = contango.prob_above(46000.0, t) - flat.prob_above(46000.0, t)
    assert gap > 0.03


def test_brackets_are_differences_of_digitals():
    surf, t = _surface(), NOW + 2 * DAY
    a, b = surf.prob_above(44000.0, t), surf.prob_above(48000.0, t)
    assert surf.prob_between(44000.0, 48000.0, t) == pytest.approx(a - b)
    assert surf.prob_between(None, 44000.0, t) == pytest.approx(1.0 - a)
    assert surf.prob_between(48000.0, None, t) == pytest.approx(b)
    ladder = [None, 42000.0, 44000.0, 46000.0, 48000.0, 50000.0, None]
    total = sum(surf.prob_between(lo, hi, t) for lo, hi in zip(ladder[:-1], ladder[1:]))
    assert total == pytest.approx(1.0, abs=1e-12)


def test_a_rescaled_surface_moves_with_the_spot():
    surf, t = _surface(), NOW + 2 * DAY
    same = surf.rescaled(46000.0, NOW)
    assert same.prob_above(47000.0, t) == pytest.approx(surf.prob_above(47000.0, t))
    up = surf.rescaled(46460.0, NOW + 60.0)
    assert up.prob_above(47000.0, t) > surf.prob_above(47000.0, t)


def test_build_surface_reproduces_the_generating_smiles():
    truth = {NOW + 1 * DAY: SVI(0.0008, 0.012, -0.3, 0.0, 0.03),
             NOW + 2 * DAY: SVI(0.0016, 0.016, -0.3, 0.0, 0.035)}
    F, quotes = 46000.0, []
    for exp, svi in truth.items():
        T = (exp - NOW) / YEAR_S
        for K in np.arange(38000.0, 54001.0, 500.0):
            k = math.log(K / F)
            iv = math.sqrt(float(svi.w(k)) / T)
            for call in (True, False):
                quotes.append(SimpleNamespace(venue="deribit", expiry_ts=exp, strike=float(K), call=call,
                                              bid_iv=iv - 0.01, ask_iv=iv + 0.01, forward=F))
    surf, reports = build_surface("BTC", quotes, spot=F, now_ts=NOW, fit_venues=("deribit",))
    assert all(r.ok for r in reports), [r.reason for r in reports]
    ref = Surface("BTC", [Slice(e, F, s) for e, s in truth.items()], F, NOW)
    t = NOW + 1.5 * DAY
    for K in (42000.0, 46000.0, 50000.0):
        assert surf.prob_above(K, t) == pytest.approx(ref.prob_above(K, t), abs=0.003)
    assert all(r.venues.get("deribit") for r in reports)


def test_build_surface_converts_the_forward_to_the_settlement_currency():
    exp = NOW + DAY
    T = DAY / YEAR_S
    quotes = [SimpleNamespace(venue="deribit", expiry_ts=exp, strike=float(K), call=K >= 46000,
                              bid_iv=0.49, ask_iv=0.51, forward=46000.0)
              for K in range(40000, 52001, 1000)]
    surf, _ = build_surface("BTC", quotes, spot=46046.0, now_ts=NOW, fit_venues=("deribit",),
                            venue_ratio={"deribit": 1.001})
    assert surf.slices[0].forward == pytest.approx(46046.0)
    assert math.sqrt(float(surf.slices[0].svi.w(0.0)) / T) == pytest.approx(0.50, abs=0.005)


# ── Q -> P ────────────────────────────────────────────────────────────────────

def test_the_default_calibration_is_the_identity():
    assert Calibration().apply(0.137, vrp=0.2) == 0.137


def test_fit_calibration_recovers_a_known_distortion():
    rnd = random.Random(3)
    alpha, beta = -0.3, 0.8
    pq, vrp, y = [], [], []
    for _ in range(20000):
        p = rnd.uniform(0.02, 0.98)
        x = alpha + beta * math.log(p / (1 - p))
        pq.append(p)
        vrp.append(rnd.uniform(-0.3, 0.3))
        y.append(1 if rnd.random() < 1 / (1 + math.exp(-x)) else 0)
    cal = fit_calibration(pq, vrp, y, ridge=1e-6)
    assert cal.alpha == pytest.approx(alpha, abs=0.08)
    assert cal.beta == pytest.approx(beta, abs=0.08)
    assert abs(cal.gamma) < 0.5
    assert cal.n == 20000
    assert brier([cal.apply(p) for p in pq], y) < brier(pq, y)
