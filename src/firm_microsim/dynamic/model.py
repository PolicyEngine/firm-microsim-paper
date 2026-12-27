"""Iso-elastic (Kleven-Waseem) structural core for the dynamic VAT-notch simulator.

This module reformulates the behavioural forward-solve onto the CORRECT
iso-elastic quasi-linear model, in which a SINGLE turnover elasticity ``e``
governs the response of turnover to the net-of-tax rate. The previous
Cobb-Douglas version was rejected because it tied the behavioural response to
the production returns ``alpha`` (implying an absurd elasticity ~90) and the
forward-solve did not depend on ``e`` at all.

All monetary quantities here are in **pounds** (not £k), matching the generated
firm-population data used for the reform costings. The iso-elastic marginal
buncher is delegated unchanged to
:meth:`notch.model.NotchModel.marginal_buncher` (it works in £k internally and
we convert at the boundary), and it agrees with our own indifference solve.

THE MODEL (implemented exactly)
-------------------------------
A firm of ability ``n`` chooses turnover ``y`` to maximise the iso-elastic
quasi-linear profit::

    pi(y; n) = R(y) - (n / (1 + 1/e)) * (y / n) ** (1 + 1/e),

with NET revenue ``R(y)`` under the schedule and marginal cost
``c'(y) = (y/n) ** (1/e)``.  ``e > 0`` is the elasticity of turnover with
respect to the net-of-tax rate. Below, ``w`` is the wedge on ``y``: in the
VAT application, the VAT fraction (see UNITS).

* Net revenue if the schedule levies effective wedge ``w(y)`` on the WHOLE
  turnover once registered::

      R(y) = (1 - w(y)) * y   (registered),     R(y) = y   (unregistered, w=0).

* Frictionless (no-tax) optimum: FOC ``1 = (y/n)**(1/e)`` => ``y = n``. So
  ``n`` is the firm's frictionless optimum.
* Registered under a FLAT wedge ``w`` on the whole base: FOC
  ``(1-w) = (y/n)**(1/e)`` => ``y = n * (1-w)**e``.
* General smooth schedule FOC:
  ``(1 - w(y)) - y * w'(y) = (y/n)**(1/e)``.

SCOPE: INTENSIVE MARGIN ONLY, REGION-CONFINED
---------------------------------------------
The behavioural layer prices the INTENSIVE margin only: each firm re-optimises
turnover *within the schedule region that contains its observed turnover*
(regions are the maximal intervals on which the effective-rate fraction ``f``
is constant). Relocation across a notch — bunching below a threshold from
above, or de-registering past a band edge — is the EXTENSIVE margin, which is
the separate analytic object (dominated region + marginal buncher) and is
deliberately out of scope here. Confining the response to the firm's own
region makes the solve a closed form, makes the ``e -> 0`` limit collapse onto
the static costing *exactly*, and removes any dependence on solver iteration
details at schedule discontinuities (a damped fixed point has no fixed point
for abilities that straddle a notch, so its iterates oscillate and the
"solution" is an artifact of the iteration count — the previous implementation
had exactly this defect).

UNITS: RECEIPTS AT CUSTOMER PRICES
----------------------------------
``y`` in the firm's problem is annual receipts at customer prices, held fixed.
A registered firm owes ``omega = tau/(1+tau)`` of its receipts (VATA 1994
s.19(2)): 1/6 at the 20% standard rate. ``TAU_MAX`` is the statutory rate on
the VAT-exclusive price; ``VAT_FRACTION`` is ``omega``, the wedge on receipts.
With ``X = delta * y`` spent on purchases carrying VAT (VAT included), a
registered firm remits ``omega (y - X)``, which in VAT-exclusive terms is
``tau (z - x)``, the liability stored in the data.

RESPONSE (formulation A: value-added tax, deductible share cancels)
-------------------------------------------------------------------
Under formulation A the firm maximises
``pi = (1 - delta)(1 - omega f(y)) y - C(y; n, e)``, so the interior optimum is
``y* = n [(1-delta)(1-omega f)]**e``. The reform response RATIO from the
baseline (fraction ``f0``) to the reform (fraction ``f1``) is therefore::

    y_star / y_obs = [(1 - omega*f1) / (1 - omega*f0)] ** e.

The deductible share ``delta`` cancels, so the response needs neither
``delta`` nor the firm's net rate: ``e`` is the sole knob
(``d ln y / d ln(1 - omega f) = e`` exactly). A firm released from full
liability scales by ``(1+tau)**e``. The ratio is clipped to the firm's
schedule region.

REFORM DEFINITIONS
------------------
Every schedule reform is a relief on the net VAT a firm would otherwise remit.
Invoice rates and input credits are unchanged.

* Reduced-rate band: a firm in the band remits the fraction ``phi = r/tau`` of
  its net VAT (0.5 for the "10%" band, 0.75 for the "15%" band). A cut in the
  invoice rate with full input credit is a different policy, can make net VAT
  negative, and is not costed (see :func:`net_vat_worked_example`).
* Taper: a firm remits the fraction ``f(y)`` of its net VAT, with ``f`` built
  from a marginal-rate schedule on receipts.

REVENUE CONVENTION
------------------
The stored net VAT remittance ``liab`` is the standard rate on value added,
``0.20 * (turnover - input)``, both excluding VAT. Under a reform schedule with
fraction ``f(y) in [0,1]``, a registered firm's reform remittance is
``liab * (y_star / y_obs) * f(y_star)``: value added stays a fixed share of
turnover, turnover is re-optimised, and the schedule fraction is applied. In
the ``e -> 0`` (no-response) limit ``y_star = y_obs`` and this reproduces the
STATIC reform costs exactly. The static costings evaluate ``f`` at the data's
turnover, which excludes VAT. ``f`` depends only on turnover relative to the
threshold, so the same fractions apply whichever measure defines the band.

CROSS-CHECKS (see :func:`crosscheck`)
-------------------------------------
1. Dominated region ``a = T* omega/(1-omega) = tau T* = £17,000``; upper edge
   £102,000.
2. Marginal buncher ``n_H(e)`` = 108,038 / 120,839 / 134,478 at
   e = 0.05 / 0.17 / 0.32 (our iso-elastic indifference solve matches
   ``notch.model`` to within £1).
3. Elasticity check: ``d ln(y_star)/d ln(1-omega f) = e`` numerically.
4. ``e -> 0`` limit: behavioural reform costs equal the static costs to
   first order in ``e`` (checked at e = 1e-6 to within £0.1m).
5. Baseline reproduction: solving the BASELINE schedule returns every firm's
   observed turnover exactly (the accounting anchor is internally consistent).
6. Raise-to-£100k invariance: the behavioural cost of a pure threshold raise
   equals its static cost at EVERY ``e`` — released firms leave the VAT base
   (their expansion is untaxed) and no other firm's effective rate changes,
   so a level move has no intensive-margin revenue offset in this model.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from firm_microsim.config import SYNTHETIC_DATA_DIR
from firm_microsim.notch.model import NotchModel, vat_fraction

# ---------------------------------------------------------------------------
# Single consistent parameter set (pounds)
# ---------------------------------------------------------------------------
TAU_MAX = 0.20          # standard rate of VAT, on the VAT-exclusive price
# Output VAT per pound of receipts at fixed customer prices, tau/(1+tau) = 1/6
# (VATA 1994 s.19(2)). This, not TAU_MAX, is the wedge in every notch formula.
VAT_FRACTION = vat_fraction(TAU_MAX)
T_STAR = 85_000.0       # registration threshold (£)
TAPER_TOP = 105_000.0   # reduced-rate band upper edge (£)
# Band top of the linear taper: a marginal remittance rate phasing 0 -> 100%
# over [T, top] meets L(top) = omega * top (no relief above the band) iff
# (top - T)/2 = omega * top, i.e. top = T / (1 - 2 * omega) = 1.5 T at the 20%
# rate: £127,500. The top is a property of the chosen shape; a steeper
# marginal rate buys a narrower band (see ``taper_band_top``).
TAPER_WIDE_TOP = T_STAR / (1.0 - 2.0 * VAT_FRACTION)

# ASSUMED sweep values for the e-sensitivity analysis. None is identified from
# the synthetic data. The low end (0.05) is the external Kleven-Waseem (2013)
# anchor; 0.17 and 0.32 are assumption choices spanning the range used in the
# threshold literature, reported to show how the costings move with e.
ELASTICITIES = (0.05, 0.17, 0.32)
E_HEADLINE = 0.17


# ---------------------------------------------------------------------------
# Iso-elastic cost, marginal cost, profit
# ---------------------------------------------------------------------------
def iso_cost(y, n, e):
    """Iso-elastic cost ``c(y;n,e) = (n/(1+1/e)) * (y/n)**(1+1/e)`` (£).

    Marginal cost ``c'(y) = (y/n)**(1/e)``; the frictionless optimum (mc=1)
    is ``y = n``.
    """
    y = np.asarray(y, dtype=float)
    p = 1.0 + 1.0 / e
    return (n / p) * (y / n) ** p


def iso_mc(y, n, e):
    """Marginal cost ``c'(y) = (y/n)**(1/e)``."""
    y = np.asarray(y, dtype=float)
    return (y / n) ** (1.0 / e)


def iso_profit(y, n, e, net):
    """Profit ``pi = net*y - c(y;n,e)`` for net revenue rate ``net`` (1 or 1-omega)."""
    y = np.asarray(y, dtype=float)
    return net * y - iso_cost(y, n, e)


# ---------------------------------------------------------------------------
# Ability recovery under the baseline £85k notch (iso-elastic accounting anchor)
# ---------------------------------------------------------------------------
def recover_ability(y_obs, e, T=T_STAR, wedge=VAT_FRACTION):
    """Recover frictionless ability ``n`` from observed turnover under the notch.

    ``y_obs < T*`` -> ``n = y_obs`` (unregistered);
    ``y_obs >= T*`` -> ``n = y_obs / (1-wedge)**e`` (registered at taxed optimum).

    Accounting anchor that rationalises the observed allocation given ``e``; NOT
    structural identification.
    """
    y_obs = np.asarray(y_obs, dtype=float)
    return np.where(y_obs < T, y_obs, y_obs / (1.0 - wedge) ** e)


# ---------------------------------------------------------------------------
# Reform schedules: effective-rate fraction (of the standard rate) at turnover y
# ---------------------------------------------------------------------------
def schedule_notch(y, T=T_STAR):
    """Hard notch: full standard rate at/above T*, zero below. Fraction in {0,1}."""
    y = np.asarray(y, dtype=float)
    return (y >= T).astype(float)


# Piecewise-flat region metadata: list of (lo, hi, fraction) half-open [lo, hi)
# intervals covering [0, inf). ``None`` marks a schedule that is NOT piecewise
# flat (the taper), for which the region-confined intensive solve is undefined.
schedule_notch.regions = [(0.0, T_STAR, 0.0), (T_STAR, np.inf, 1.0)]


def make_schedule_notch(T=T_STAR):
    """Hard notch at threshold ``T`` (piecewise flat, with ``.regions``)."""

    def sched(y):
        return schedule_notch(y, T=T)

    sched.regions = [(0.0, T, 0.0), (T, np.inf, 1.0)]
    return sched


def make_schedule_raise(T_new=100_000.0):
    """Raise the threshold to ``T_new``: the notch simply moves to ``T_new``."""

    def sched(y):
        y = np.asarray(y, dtype=float)
        return (y >= T_new).astype(float)

    sched.regions = [(0.0, float(T_new), 0.0), (float(T_new), np.inf, 1.0)]
    return sched


def schedule_taper_average(y, T=T_STAR, top=TAPER_TOP):
    """Legacy taper: *average* effective fraction phases 0 -> 1 linearly over
    [T, top].

    Retained only for recosting/comparison. This schedule is NOT monotone in
    net revenue: with liability omega * f(y) * y = omega * (y - T) / (top - T)
    * y, net revenue R(y) = y * (1 - omega * (y - T) / (top - T)) peaks strictly
    inside the band and declines toward ``top``, creating a dominated interval and
    an implied marginal remittance rate above 100%. Use ``schedule_taper`` for the
    monotone design.
    """
    y = np.asarray(y, dtype=float)
    return np.clip((y - T) / (top - T), 0.0, 1.0)


schedule_taper_average.regions = None


def schedule_taper_marginal_relief(y, T=T_STAR, top=TAPER_TOP):
    """Marginal-relief taper: the *marginal* remittance rate phases 0 -> omega
    linearly over [T, top], so net revenue is strictly increasing everywhere and
    no dominated interval exists.

    Retained only for comparison — NOT the shipped design. Above ``top`` the
    liability is omega * (y - (top + T)/2) forever, i.e. every firm above the
    nominal band keeps a permanent relief of omega * (top + T)/2 on its
    remittance base. The policy's incidence is therefore economy-wide above T,
    not band-confined. Use ``schedule_taper`` (the wide-band design) for a
    band-confined monotone taper.

    Liability in the band is the integral of the marginal rate,

        L(y) = omega * (y - T)**2 / (2 * (top - T)),

    which as an *average*-rate fraction f (with L = omega * f(y) * y) is

        f(y) = (y - T)**2 / (2 * (top - T) * y),          T <= y <= top,
        f(y) = (y - (top + T) / 2) / y,                   y > top.

    The marginal remittance rate is omega * (y - T) / (top - T) <= omega < 1
    throughout the band, so d/dy [ y * (1 - omega * f(y)) ] = 1 - marginal rate
    > 0: net revenue never falls. f is continuous at ``top`` and at ``T`` (f=0).

    Note this design reaches the full standard rate only asymptotically above
    ``top`` rather than exactly at ``top``.
    """
    y = np.asarray(y, dtype=float)
    T = float(T)
    top = float(top)
    band = (y >= T) & (y <= top)
    above = y > top
    f = np.zeros_like(y, dtype=float)
    # Guard division by zero at y == 0 (f stays 0 there since band/above are False).
    safe_y = np.where(y > 0, y, 1.0)
    f = np.where(band, (y - T) ** 2 / (2.0 * (top - T) * safe_y), f)
    f = np.where(above, (y - (top + T) / 2.0) / safe_y, f)
    return f


schedule_taper_marginal_relief.regions = None


def schedule_taper(y, T=T_STAR, top=TAPER_WIDE_TOP, wedge=VAT_FRACTION):
    """Wide-band monotone taper: the *marginal* remittance rate phases 0 -> 100%
    linearly over [T, top], with ``top = T / (1 - 2 * wedge)`` chosen so the
    liability meets the full-liability line wedge * y exactly at ``top``.

    Liability in the band is the integral of the marginal rate m(y) =
    (y - T) / (top - T):

        L(y) = (y - T)**2 / (2 * (top - T)),          T <= y <= top,
        L(y) = wedge * y,                              y > top,

    which as an *average*-rate fraction f (with L = wedge * f(y) * y) is

        f(y) = (y - T)**2 / (2 * wedge * (top - T) * y),     T <= y <= top,
        f(y) = 1,                                             y > top.

    Continuity at ``top`` requires (top - T)/2 = wedge * top, i.e.
    top = T / (1 - 2 * wedge): £127,500 at the 20% rate. The design is
    band-confined (zero relief above ``top``), continuous at both edges
    (f(T) = 0, f(top) = 1), and net revenue R(y) = y - L(y) has
    dR/dy = 1 - m(y) >= 0 throughout, vanishing only at the single point
    ``top``: no dominated interval of positive measure, at the price of a
    marginal remittance rate that reaches 100% at the band top.

    Monotone net revenue rules out a dominated interval. It does not make every
    firm's problem single-peaked: the marginal rate jumps up at ``T`` only for
    the constant-rate design, and falls at ``top`` for both, so two local
    optima can straddle the band top (see tests/test_taper_monotone.py).

    A narrower band is feasible at a higher marginal rate. Net revenue at full
    liability is (1 - wedge) * top, which exceeds T for any top above
    T / (1 - wedge) = £102,000; a band ending at £105,000 needs a constant
    marginal rate of 87.5% (see :func:`taper_band_top`).
    """
    y = np.asarray(y, dtype=float)
    T = float(T)
    top = float(top)
    band = (y >= T) & (y <= top)
    above = y > top
    f = np.zeros_like(y, dtype=float)
    # Guard division by zero at y == 0 (f stays 0 there since band/above are False).
    safe_y = np.where(y > 0, y, 1.0)
    f = np.where(band, (y - T) ** 2 / (2.0 * wedge * (top - T) * safe_y), f)
    f = np.where(above, 1.0, f)
    return f


# The taper's fraction varies continuously with y, so it has no flat regions:
# its intensive response cannot be priced by the region-confined solve (and its
# marginal-rate channel is not represented by the flat-rate FOC), so the
# behavioural layer excludes it.
schedule_taper.regions = None


def taper_band_top(m: float, T=T_STAR, wedge=VAT_FRACTION) -> float:
    """Band top ``U(m) = m T / (m - wedge)`` of a band-confined taper with a
    CONSTANT marginal remittance rate ``m`` on ``[T, U]``.

    Continuity with the full-liability line requires ``m (U - T) = wedge U``.
    ``m`` must exceed ``wedge``; ``m -> 1`` gives the infimum ``T/(1-wedge)``
    (= £102,000: net revenue flat across the band, weakly dominated),
    ``m = 0.875`` gives £105,000, and ``m = 0.5`` gives £127,500 -- the same
    band top the linear 0->100% design reaches, at half its peak marginal
    rate. The band top is therefore a property of the chosen shape, not a
    requirement of removing the notch.
    """
    if m <= wedge:
        raise ValueError("constant marginal rate must exceed the VAT fraction")
    return m * T / (m - wedge)


def make_schedule_taper_flat(m: float = 0.5, T=T_STAR, wedge=VAT_FRACTION):
    """Band-confined taper with a CONSTANT marginal remittance rate ``m``.

    Liability ``L(y) = m (y - T)`` on ``[T, U(m)]`` and ``wedge y`` above;
    the average-rate fraction is ``f = m (y - T) / (wedge y)`` in the band.
    Net revenue has slope ``1 - m > 0`` throughout, so no dominated interval
    exists and the peak marginal rate is ``m`` rather than the 100% the linear
    design reaches at its top. Default ``m = 0.5`` shares the shipped linear
    taper's band top (£127,500) for a like-for-like cost comparison.
    """
    top = taper_band_top(m, T, wedge)

    def sched(y):
        y = np.asarray(y, dtype=float)
        T_ = float(T)
        band = (y >= T_) & (y <= top)
        above = y > top
        f = np.zeros_like(y, dtype=float)
        safe_y = np.where(y > 0, y, 1.0)
        f = np.where(band, m * (y - T_) / (wedge * safe_y), f)
        f = np.where(above, 1.0, f)
        return f

    sched.regions = None
    sched.band_top = top
    sched.marginal_rate = m
    return sched


def make_schedule_reduced_rate(tau_low, T=T_STAR, top=TAPER_TOP, tau_std=TAU_MAX):
    """Reduced-rate band: firms in the band remit ``phi = tau_low/tau_std`` of
    their net VAT; firms above ``top`` remit all of it.

    Both arguments are statutory rates and only their ratio enters. This is a
    relief on net remittance: invoice rates and input credits are unchanged.
    """
    frac_low = tau_low / tau_std

    def sched(y):
        y = np.asarray(y, dtype=float)
        f = np.zeros_like(y, dtype=float)
        band = (y >= T) & (y <= top)
        f[band] = frac_low
        f[y > top] = 1.0
        return f

    sched.regions = [
        (0.0, float(T), 0.0),
        (float(T), float(top), float(frac_low)),
        (float(top), np.inf, 1.0),
    ]
    return sched


def schedule_effective_wedge(schedule, y, wedge=VAT_FRACTION):
    """Effective wedge on receipts ``wedge * fraction(y)``."""
    return wedge * np.asarray(schedule(y), dtype=float)


def net_vat_worked_example(sales=100_000.0, inputs=60_000.0, rate=0.10, tau=TAU_MAX):
    """Net VAT (£) of one firm under the costed relief and an invoice-rate cut.

    ``sales`` and ``inputs`` exclude VAT. ``relief`` is the costed definition,
    the fraction ``rate/tau`` of net VAT. ``invoice_rate`` charges ``rate`` on
    sales with inputs still bearing ``tau`` and fully credited; it can be
    negative and is not costed in the paper.
    """
    baseline = tau * (sales - inputs)
    return {
        "baseline": baseline,
        "relief": rate / tau * baseline,
        "invoice_rate": rate * sales - tau * inputs,
    }


# ---------------------------------------------------------------------------
# Forward solver: region-confined iso-elastic response under a reform schedule
# ---------------------------------------------------------------------------
def forward_solve_iso_batch(
    n,
    e,
    schedule,
    tau0,
    *,
    T=T_STAR,
    y_obs=None,
    base_schedule=schedule_notch,
    wedge=VAT_FRACTION,
):
    """Vectorised region-confined INTENSIVE-margin response (closed form).

    Each firm's observed turnover ``y_obs`` is anchored as optimal under the
    BASELINE schedule (the £85k notch, fraction ``f0``). Under a reform whose
    fraction on the firm's own region is ``f1``, the formulation-A optimum is::

        y_star = y_obs * [(1 - wedge*f1) / (1 - wedge*f0)] ** e,

    the deductible share cancelling in the ratio, then clipped to the reform
    region containing ``y_obs``. Firms whose region fraction is unchanged
    (``f1 = f0``) do not move; released firms (``f1 = 0 < f0``) expand toward
    their frictionless optimum but remit nothing; band firms scale up as the
    band rate falls, clipped at the band top. Crossing a notch (the extensive
    margin) is out of scope by construction — see the module docstring.

    ``n`` and ``tau0`` are accepted for API compatibility; the formulation-A
    response ratio requires neither (the VAT fraction ``wedge`` and the
    schedule fractions pin it). ``schedule`` must be piecewise flat (a
    ``.regions`` attribute); the taper has ``regions = None`` and raises.
    Returns ``y_star`` (£), same shape as ``y_obs``.
    """
    regions = getattr(schedule, "regions", None)
    if regions is None:
        raise ValueError(
            "region-confined intensive solve requires a piecewise-flat "
            "schedule; the graduated taper is excluded from the behavioural "
            "layer (its rate varies continuously with turnover)."
        )
    if y_obs is None:
        raise TypeError("forward_solve_iso_batch requires y_obs (observed £)")

    y_obs = np.asarray(y_obs, dtype=float)
    good = np.isfinite(y_obs) & (y_obs > 0)

    f0 = np.asarray(base_schedule(y_obs), dtype=float)
    f1 = np.asarray(schedule(y_obs), dtype=float)

    ratio = ((1.0 - wedge * f1) / (1.0 - wedge * f0)) ** e
    y_star = y_obs * ratio

    # Clip into the reform region containing y_obs. Region membership follows
    # the schedule callable itself (fraction match), so boundary conventions
    # (e.g. an inclusive band top) agree exactly with the static evaluation.
    penny = 0.01
    for lo, hi, frac in regions:
        member = good & (np.abs(f1 - frac) < 1e-12) & (y_obs >= lo)
        if not np.any(member):
            continue
        if np.isfinite(hi):
            f_at_hi = float(np.asarray(schedule(np.array([hi])), dtype=float)[0])
            hi_clip = hi if abs(f_at_hi - frac) < 1e-12 else hi - penny
        else:
            hi_clip = np.inf
        y_star = np.where(member, np.clip(y_star, lo, hi_clip), y_star)

    return np.where(good, y_star, y_obs)


def forward_solve_iso(y_obs, e, schedule, tau0=TAU_MAX, **kw):
    """Scalar wrapper around :func:`forward_solve_iso_batch`.

    The first argument is the firm's observed (baseline-anchored) turnover in
    pounds; the response ratio is governed solely by ``e``, the VAT fraction,
    and the baseline/reform schedule fractions at that turnover.
    """
    out = forward_solve_iso_batch(
        None, e, schedule, tau0, y_obs=np.atleast_1d(float(y_obs)), **kw)
    return float(out[0])


# ---------------------------------------------------------------------------
# Marginal buncher (delegate to the verified notch.model implementation),
# with an independent iso-elastic cross-check.
# ---------------------------------------------------------------------------
def marginal_buncher(e, vintage="2023-24"):
    """Return ``(n_H, dy_star)`` in £, delegating to the verified notch model."""
    m = NotchModel(vintage)
    nH_k, dy_k = m.marginal_buncher(e)
    return nH_k * 1000.0, dy_k * 1000.0


def marginal_buncher_iso(e, T=T_STAR, wedge=VAT_FRACTION, delta=0.0):
    """Iso-elastic indifference solve for the marginal buncher (£).

    Solves ``pi_bunch(T*; n) = pi_register(y1; n)`` for ``n`` under
    formulation A with deductible-input share ``delta``: bunching yields
    ``(1-delta) T* - C(T*)`` and registering yields
    ``(1-delta)(1-wedge) y1 - C(y1)`` at ``y1 = n[(1-delta)(1-wedge)]**e``. The
    deductible share does NOT cancel here (it scales revenue but not the
    own-factor cost), so ``n_H`` rises with ``delta``; ``delta = 0`` reproduces
    the turnover-tax solve in :mod:`firm_microsim.notch.model`.
    """
    from scipy.optimize import brentq

    va = 1.0 - delta
    net_reg = va * (1.0 - wedge)

    def gap(n):
        # Best unregistered choice: the untaxed optimum, capped at the
        # threshold (a firm cannot stay unregistered above T*).
        y_u = min(T, n * va ** e)
        u_bunch = iso_profit(y_u, n, e, net=va)
        # Registered optimum; registering with y1 < T* is never chosen (it is
        # dominated by staying unregistered at y1), so the branch starts at T*.
        y1 = max(T, n * net_reg ** e)
        u_tax = iso_profit(y1, n, e, net=net_reg)
        return float(u_bunch - u_tax)

    # At n_lo the registered optimum is exactly T*, where bunching strictly
    # wins (same turnover, no tax), so gap(lo) > 0 and the root lies above.
    lo = T / net_reg ** e * (1.0 + 1e-9)
    hi = lo * 2.0
    while gap(hi) > 0 and hi < T * 1e3:
        hi *= 1.5
    n_H = brentq(gap, lo, hi)
    return float(n_H), float(n_H - T)


def dominated_region_width(T=T_STAR, wedge=VAT_FRACTION):
    """Dominated-region width ``a = T*wedge/(1-wedge)`` (£ of receipts).

    At ``wedge = tau/(1+tau)`` this is ``tau * T``: £17,000 at £85,000.
    """
    return T * wedge / (1.0 - wedge)


# ---------------------------------------------------------------------------
# Reform revenue: static and behavioural (iso-elastic, e-governed)
# ---------------------------------------------------------------------------
def reform_revenue(
    df,
    schedule,
    e,
    *,
    behavioural,
    T=T_STAR,
    wedge=VAT_FRACTION,
    band_lo=70_000.0,
    band_hi=130_000.0,
    near_lo=83_000.0,
    near_hi=85_000.0,
    move_tol=500.0,
):
    """Revenue change of a reform vs the £85k hard-notch baseline (iso-elastic).

    ``df`` must provide ``turnover`` (£), ``liab`` (£, baseline net VAT
    remittance), and ``weight``.

    A firm's remittance under a schedule with effective-rate fraction ``f(y)``
    is ``liab * (y/y_obs) * f(y)``: net VAT stays proportional to turnover
    (value added a fixed share) and the schedule fraction is applied.

    BASELINE (a notch at ``T``, £85k by default) and REFORM are evaluated
    SYMMETRICALLY through the
    same region-confined forward solve:

    * STATIC (``behavioural=False``): turnover fixed at observed; only the
      effective-rate fraction changes (notch ``f=1`` above T* vs the reform's
      ``f``).  This reproduces the trusted static reform costs.
    * BEHAVIOURAL: firms in ``[band_lo, band_hi]`` re-optimise turnover within
      their own schedule region (formulation-A ratio, elasticity ``e``) — under
      the £85k notch for the baseline (``t_notch``, which reproduces observed
      turnover exactly: the accounting anchor) and under the reform schedule
      (``t_new``). As ``e -> 0`` the ratio -> 1, so the behavioural cost
      collapses onto the static cost exactly (cross-check 4).

    Returns a dict with baseline/reform revenue, the change vs baseline, the
    number of firms re-optimising, the near-threshold mass change, and the
    notch-baseline / reform turnover vectors (for figures).
    """
    t_obs = df["turnover"].to_numpy(dtype=float)
    liab = df["liab"].to_numpy(dtype=float)
    w = df["weight"].to_numpy(dtype=float)

    # Firm-specific baseline net VAT rate (share of turnover actually remitted).
    # Not needed for the formulation-A response ratio (the deductible share
    # cancels); retained for diagnostics.
    with np.errstate(divide="ignore", invalid="ignore"):
        tau0 = np.where(t_obs > 0, liab / t_obs, 0.0)

    band = (t_obs >= band_lo) & (t_obs <= band_hi)
    idx = np.where(band)[0]

    # Baseline notch at the caller's threshold T (not the module default).
    notch = make_schedule_notch(T)

    if behavioural:
        t_new = t_obs.copy()
        t_new[idx] = forward_solve_iso_batch(
            None, e, schedule, tau0[idx], T=T, y_obs=t_obs[idx],
            base_schedule=notch, wedge=wedge)
        # Baseline turnover under the £85k notch via the SAME machinery — this
        # must reproduce observed turnover exactly (accounting anchor).
        t_notch = t_obs.copy()
        t_notch[idx] = forward_solve_iso_batch(
            None, e, notch, tau0[idx], T=T, y_obs=t_obs[idx],
            base_schedule=notch, wedge=wedge)
        anchor_gap = float(np.max(np.abs(t_notch - t_obs))) if idx.size else 0.0
        if anchor_gap > 1e-6:
            raise AssertionError(
                f"baseline solve failed to reproduce observed turnover "
                f"(max gap £{anchor_gap:.4f}) — accounting anchor violated"
            )
    else:
        t_new = t_obs
        t_notch = t_obs

    with np.errstate(divide="ignore", invalid="ignore"):
        scale_new = np.where(t_obs > 0, t_new / t_obs, 1.0)
        scale_notch = np.where(t_obs > 0, t_notch / t_obs, 1.0)
    frac_new = np.asarray(schedule(t_new), dtype=float)
    frac_notch = np.asarray(notch(t_notch), dtype=float)

    rev_baseline = float(np.sum(liab * scale_notch * frac_notch * w))
    rev_reform = float(np.sum(liab * scale_new * frac_new * w))

    d_rev = rev_reform - rev_baseline

    # Firms affected: facing a changed effective rate at observed y, or moving.
    frac_notch_at_obs = np.asarray(notch(t_obs), dtype=float)
    frac_reform_at_obs = np.asarray(schedule(t_obs), dtype=float)
    rate_changed = np.abs(frac_reform_at_obs - frac_notch_at_obs) > 1e-9
    moved = np.abs(t_new - t_notch) > move_tol
    affected = rate_changed | moved
    n_affected = float(np.sum(w[affected]))
    n_moved = float(np.sum(w[moved]))

    def wmass(arr):
        m = (arr >= near_lo) & (arr < near_hi)
        return float(np.sum(w[m]))

    near_notch = wmass(t_notch)
    near_reform = wmass(t_new)

    return {
        "e": e,
        "rev_baseline": rev_baseline,
        "rev_reform": rev_reform,
        "d_rev": d_rev,
        "n_affected": n_affected,
        "n_moved": n_moved,
        "near_baseline": near_notch,
        "near_reform": near_reform,
        "near_change": near_reform - near_notch,
        "t_new": t_new,
        "t_notch": t_notch,
    }


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
REFORM_DATA = SYNTHETIC_DATA_DIR / "synthetic_firms_2023-24.csv"


def load_reform_data(path=REFORM_DATA):
    """Load the reform-costing dataset (£ units), in-scope liabilities only."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found - generate it first with:\n"
            "  firm-microsim --vintage 2023-24 --output synthetic_firms_2023-24.csv"
        )
    df = pd.read_csv(
        path,
        usecols=["annual_turnover_k", "vat_liability_k", "weight", "vat_scope", "vat_registered"],
    )
    # Out-of-scope enterprises (PAYE-only / exempt-sector, issue #37) face no
    # VAT schedule: drop them so every reform is priced, and every firm
    # counted, on the in-scope population only.
    df = df[df["vat_scope"].astype(bool)].reset_index(drop=True)
    out = pd.DataFrame()
    out["turnover"] = df["annual_turnover_k"].to_numpy(dtype=float) * 1000.0
    out["liab"] = df["vat_liability_k"].to_numpy(dtype=float) * 1000.0
    out["weight"] = df["weight"].to_numpy(dtype=float)
    return out


# ---------------------------------------------------------------------------
# Reform registry
# ---------------------------------------------------------------------------
def build_reforms():
    """Map reform name -> (schedule, display label)."""
    return {
        "raise100k": (make_schedule_raise(100_000.0),
                      "Raise threshold to £100k"),
        "taper": (schedule_taper, "Graduated taper (£85k→£127.5k, monotone)"),
        "taper_flat50": (make_schedule_taper_flat(0.5),
                         "Flat 50% marginal taper (£85k→£127.5k)"),
        "rate10": (make_schedule_reduced_rate(0.10),
                   "Reduced rate 10% (£85k–£105k)"),
        "rate15": (make_schedule_reduced_rate(0.15),
                   "Reduced rate 15% (£85k–£105k)"),
    }


# ---------------------------------------------------------------------------
# Cross-check harness
# ---------------------------------------------------------------------------
def crosscheck(verbose=True, data_path=REFORM_DATA):
    """Assert analytic invariants and data-derived consistency checks.

    (1) dominated region; (2) marginal buncher vs notch.model AND our own
    iso-elastic indifference solve; (3) ELASTICITY check
    d ln y*/d ln(1-wedge) = e; (4) e -> 0 behavioural costs converge to the static
    costs computed from the in-repository reform dataset.
    """
    results = []

    def record(name, value, unit=""):
        results.append((name, value, None, None, True, unit))

    def check(name, value, target, tol, unit=""):
        ok = abs(value - target) <= tol
        results.append((name, value, target, tol, ok, unit))
        if not ok:
            raise AssertionError(
                f"CROSSCHECK FAILED: {name} = {value:,.4f}{unit} "
                f"(target {target:,.4f}{unit} +/- {tol:g})"
            )

    # 1. Dominated region.
    a = dominated_region_width()
    check("dominated_region a", a, 17_000.0, 0.01, " GBP")
    check("dominated_region upper edge T*+a", T_STAR + a, 102_000.0, 0.01, " GBP")

    # 2. Marginal buncher: notch.model vs our independent iso-elastic solve.
    for e, tgt, tol in [(0.05, 108_038.0, 1.0),
                        (0.17, 120_839.0, 1.0),
                        (0.32, 134_478.0, 1.0)]:
        nH, _ = marginal_buncher(e)
        nH_iso, _ = marginal_buncher_iso(e)
        check(f"marginal_buncher(e={e}) [notch.model]", nH, tgt, tol, " GBP")
        check(f"marginal_buncher(e={e}) [iso self-solve]", nH_iso, tgt, tol, " GBP")
        # The two solves must agree with each other.
        check(f"buncher agreement(e={e})", nH_iso, nH, 1.0, " GBP")

    # 3. ELASTICITY CHECK: d ln(y*)/d ln(1 - omega*f) = e for a registered firm.
    #    Probe two wide reduced-rate bands (fractions 0.5 and 0.6); the log
    #    response ratio must equal e exactly.
    y_probe = 200_000.0
    for e in (0.05, 0.17, 0.32):
        s_a = make_schedule_reduced_rate(0.10, top=1e9)
        s_b = make_schedule_reduced_rate(0.12, top=1e9)
        y_a = forward_solve_iso(y_probe, e, s_a)
        y_b = forward_solve_iso(y_probe, e, s_b)
        elas = (np.log(y_a) - np.log(y_b)) / (
            np.log(1 - 0.5 * VAT_FRACTION) - np.log(1 - 0.6 * VAT_FRACTION))
        check(f"elasticity d ln y*/d ln(1-omega f) (e={e})", elas, e, 1e-9, "")

    # Static + behavioural reform costs on the in-repository population.
    df = load_reform_data(data_path)
    t = df["turnover"].to_numpy()
    liab = df["liab"].to_numpy()
    w = df["weight"].to_numpy()
    base = float(np.sum(liab[(t >= T_STAR)] * w[(t >= T_STAR)]))
    record("baseline registered base", base / 1e9, " bn")

    reforms = build_reforms()
    static_costs = {}
    for rname, (sched, _label) in reforms.items():
        # Static (all reforms, including the taper).
        rs = reform_revenue(df, sched, E_HEADLINE, behavioural=False)
        static_costs[rname] = rs["d_rev"]
        record(f"static {rname}", rs["d_rev"], " GBP")
        if getattr(sched, "regions", None) is None:
            continue  # taper: behavioural layer excluded (non-flat schedule)
        # 4. e -> 0 nesting must be EXACT (to £0.1m at e = 1e-6). The baseline
        # reproduction (check 5) is asserted inside reform_revenue itself.
        rb = reform_revenue(df, sched, 1e-6, behavioural=True)
        check(f"behavioural(e->0) {rname}", rb["d_rev"], rs["d_rev"], 0.1e6, " GBP")

    # 6. Raise-to-£100k invariance: a pure level move has NO intensive-margin
    # revenue offset — behavioural cost equals static cost at EVERY swept e
    # (released firms leave the base; no other firm's effective rate changes).
    sched_raise, _ = reforms["raise100k"]
    for e in ELASTICITIES:
        rb = reform_revenue(df, sched_raise, e, behavioural=True)
        check(f"raise100k behavioural==static (e={e})",
              rb["d_rev"], static_costs["raise100k"], 0.1e6, " GBP")

    if verbose:
        print("CROSSCHECK PASSED — analytic invariants and repo-data checks passed:")
        print(f"  {'object':<42}{'value':>18}{'target':>16}{'tol':>12}  ok")
        for name, val, tgt, tol, ok, unit in results:
            if tgt is None:
                print(f"  {name:<42}{val:>16,.4f}{unit:<5}{'data':>14}"
                      f"{'--':>12}  {'PASS' if ok else 'FAIL'}")
            else:
                print(f"  {name:<42}{val:>16,.4f}{unit:<5}{tgt:>14,.4f}"
                      f"{tol:>12,.4g}  {'PASS' if ok else 'FAIL'}")
    return results


if __name__ == "__main__":  # pragma: no cover
    crosscheck()
