#!/usr/bin/env python3
"""
Bayesian Updating Model v4 — SLS REGAL Phase 3
==============================================

Methodology corrections layered on top of v3, plus engagement with the
"cure-fraction" thesis circulating in retail-investor due-diligence.

Fixes vs v3
-----------
A. Calendar correction.
     v2/v3 assumed trial start Jan 2022 (Month 0) → today = Month 52.
     Per ClinicalTrials.gov NCT04229979, actual start = Feb 8, 2021.
     v4 timeline (months from Feb 2021):
        ENROLLMENT_END  = 26   (≈ Apr 2023)
        M_60_EVENTS     = 46   (IDMC futility press release, ~Jan 2025)
        M_72_DEATHS     = 58   (10-K filing, Dec 26, 2025)
        EVIDENCE_MONTH  = 62   (today, Apr 2026)
     The 72-death cutoff and "today" are 10–14 months further into trial
     follow-up than v3 modelled, so each patient has more time to die
     under any given (HR, BAT mOS).  72 deaths in this longer window is a
     stronger signal than v3 implied.

B. Population correction (BAT prior).
     v2/v3 walkthrough described the population as "CR1 or CR2", which led
     to a control-median prior anchored on QUAZAR-AML-001 (placebo 14.8 mo).
     The actual REGAL population is **CR2/CRp2 only** — patients in second
     remission after salvage, a meaningfully worse-prognosis cohort than
     QUAZAR's CR1.  v4 uses N(10, 3) over [5, 18] which is more defensible
     for CR2/CRp2 BAT (HMA, venetoclax, low-dose ara-C, observation).

C. Cure-fraction mixture for the GPS arm.
     v3:  GPS survival ~ Exponential(median = ctrl_mOS / HR)
     v4:  GPS survival ~ Mixture
              with prob π:    "cured" (effectively never relapses)
              with prob 1−π:  Exponential(median = m_residual)
     This is mechanistically appropriate for an immunotherapy that produces
     a long-survivor plateau in some patients but not others.  The
     Reddit/HLA-decomposition thesis argues the cure fraction is real but
     bounded around 30–50% (HLA-A*02:01 + drives most of the plateau).
     v4 uses a *broad* prior π ~ Uniform(0, 0.5) — agnostic over both
     "no cure plateau" (π = 0) and "Reddit-style ~50% cure" (π = 0.5).

D. Reparameterise success.
     v3 reported P(true HR ≤ 0.64), where "true HR" is well defined under
     proportional hazards but not under a cure mixture.  v4 reports the
     more direct quantity:
        P(success)  =  P(observed person-time HR at the 80th event ≤ 0.64)
     marginalised over the posterior on (π, m_residual, m_BAT).
     The HR threshold 0.64 still corresponds to log-rank p < 0.05 at 80
     events with ~equal allocation.

E. Use the M46-events data point.
     v3 used the IDMC futility pass as a soft indicator on observed HR at
     event 60.  The fact that the 60th event occurred at ~Month 46 is also
     informative.  v4 adds a Gaussian on (m_60_sim − 46, σ = 3 months).

What's still NOT modelled
-------------------------
  • Crossover (open-label trial; BAT patients can pursue other therapies)
  • HLA-stratified subgroups within the GPS arm (the "real" mixture)
  • Non-PH in the BAT arm itself (Weibull k = 0.85 is one shape choice)
  • Site-level dropout heterogeneity
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import lognorm, norm
from scipy.special import ndtr

# ──────────────────────────────────────────────────────────────────────
# Trial design constants (verified from ClinicalTrials.gov NCT04229979)
# ──────────────────────────────────────────────────────────────────────
N_CONTROL       = 64
N_TREATMENT     = 63
ENROLLMENT_END  = 26              # months  (Feb 2021 → Apr 2023, approx.)
TARGET_EVENTS   = 80
HR_THRESHOLD    = 0.64

# Calendar (months since Feb 2021)
M_60_EVENTS     = 46              # IDMC futility press release (Jan 2025)
M_60_EVENTS_SD  = 3               # uncertainty in exact event-60 timing
M_72_DEATHS     = 58              # 10-K data cutoff (Dec 26, 2025)
EVIDENCE_MONTH  = 62              # today (Apr 2026)

# Survival shapes
CONTROL_SHAPE   = 0.85            # Weibull k for BAT arm

# Censoring (administrative dropout)
CENSORING_MEDIAN_MONTHS = 60.0
CENSORING_HAZARD_RATE   = np.log(2.0) / CENSORING_MEDIAN_MONTHS

# Soft likelihood components
DEATH_COUNT_SIGMA       = 5.0
FUTILITY_HR_CENTER      = 1.00
FUTILITY_HR_SCALE       = 0.15
ANNOUNCE_LAG_MEAN       = 2.5
ANNOUNCE_LAG_SD         = 1.5
ACCRUAL_BACKLOADED_PROB = 0.5

# 3-D parameter grid
BAT_GRID    = np.linspace(5.0, 18.0, 8)        # CR2/CRp2 BAT median (mo)
PI_GRID     = np.linspace(0.0, 0.5, 6)         # GPS cure fraction
RES_GRID    = np.linspace(8.0, 40.0, 9)        # GPS residual mOS (uncured)

N_SIMS_PER_POINT = 2000
RNG_SEED         = 2026


# ====================================================================
# 1.  PRIORS
# ====================================================================
def build_bat_prior(grid):
    """N(10, 3) truncated to grid — defensible for CR2/CRp2 BAT."""
    p = norm.pdf(grid, loc=10.0, scale=3.0)
    return p / np.trapezoid(p, grid)


def build_pi_prior(grid):
    """Uniform(0, 0.5) — agnostic over no-cure vs Reddit-style cure."""
    p = np.ones_like(grid)
    return p / np.trapezoid(p, grid)


def build_res_prior(grid):
    """Uniform over residual GPS mOS — broad."""
    p = np.ones_like(grid)
    return p / np.trapezoid(p, grid)


# ====================================================================
# 2.  VECTORISED SIMULATOR
# ====================================================================
def _simulate_batch(bat_med, res_med, cure_frac, n_sims, rng):
    """
    Returns six arrays, each shape (n_sims,):
       d72_at_M58   — observed deaths by Month 58
       m_60th       — calendar month of 60th observed death
       m_80th       — calendar month of 80th observed death (np.inf if none)
       hr_at_60     — person-time HR at 60th event
       hr_at_80     — person-time HR at 80th event (np.nan if none)
       reached_80   — boolean
    """
    backloaded = rng.random(n_sims) < ACCRUAL_BACKLOADED_PROB
    u_c = rng.uniform(0.0, 1.0, size=(n_sims, N_CONTROL))
    u_t = rng.uniform(0.0, 1.0, size=(n_sims, N_TREATMENT))
    b_c = rng.beta(5.0, 1.0, size=(n_sims, N_CONTROL))
    b_t = rng.beta(5.0, 1.0, size=(n_sims, N_TREATMENT))
    entry_c = ENROLLMENT_END * np.where(backloaded[:, None], b_c, u_c)
    entry_t = ENROLLMENT_END * np.where(backloaded[:, None], b_t, u_t)

    # BAT: Weibull k=0.85
    bat_scale = bat_med / (np.log(2.0) ** (1.0 / CONTROL_SHAPE))
    surv_c    = bat_scale * rng.weibull(CONTROL_SHAPE, size=(n_sims, N_CONTROL))

    # GPS: cure mixture.
    is_cured     = rng.random(size=(n_sims, N_TREATMENT)) < cure_frac
    res_scale    = res_med / np.log(2.0)
    surv_uncured = res_scale * rng.standard_exponential(size=(n_sims, N_TREATMENT))
    surv_t       = np.where(is_cured, 1.0e9, surv_uncured)  # cured → never dies

    # Independent censoring
    cens_c = rng.exponential(scale=1.0/CENSORING_HAZARD_RATE, size=(n_sims, N_CONTROL))
    cens_t = rng.exponential(scale=1.0/CENSORING_HAZARD_RATE, size=(n_sims, N_TREATMENT))

    obs_c, obs_t           = np.minimum(surv_c, cens_c), np.minimum(surv_t, cens_t)
    is_death_c, is_death_t = surv_c <= cens_c, surv_t <= cens_t
    cal_c, cal_t           = entry_c + obs_c, entry_t + obs_t

    deaths_c = np.where(is_death_c, cal_c, np.inf)
    deaths_t = np.where(is_death_t, cal_t, np.inf)
    pooled   = np.concatenate([deaths_c, deaths_t], axis=1)
    psort    = np.sort(pooled, axis=1)

    d72_at_M58 = np.sum(pooled <= M_72_DEATHS, axis=1)
    m_60th     = psort[:, 60 - 1]                       # may be inf in extreme π
    m_80th     = psort[:, TARGET_EVENTS - 1]            # may be inf
    reached_80 = ~np.isinf(m_80th)

    def _person_time_hr(cutoff):
        cutoff_2d = cutoff[:, None]
        d_c_ = np.sum(is_death_c & (cal_c <= cutoff_2d), axis=1)
        d_t_ = np.sum(is_death_t & (cal_t <= cutoff_2d), axis=1)
        end_c = np.minimum(cal_c, cutoff_2d)
        end_t = np.minimum(cal_t, cutoff_2d)
        pt_c = np.sum(np.maximum(0.0, end_c - entry_c), axis=1)
        pt_t = np.sum(np.maximum(0.0, end_t - entry_t), axis=1)
        ok = (~np.isinf(cutoff)) & (d_c_ > 0) & (pt_c > 0) & (pt_t > 0)
        pt_c_s = np.where(ok, pt_c, 1.0)
        pt_t_s = np.where(ok, pt_t, 1.0)
        d_c_s  = np.where(ok, d_c_, 1)
        rate_c = d_c_s / pt_c_s
        rate_t = d_t_ / pt_t_s
        return np.where(ok & (rate_c > 0), rate_t / np.where(rate_c > 0, rate_c, 1.0), np.nan)

    hr_at_60 = _person_time_hr(m_60th)
    hr_at_80 = _person_time_hr(m_80th)

    return d72_at_M58, m_60th, m_80th, hr_at_60, hr_at_80, reached_80


# ====================================================================
# 3.  SOFT LIKELIHOOD COMPONENTS
# ====================================================================
def _p_idmc_pass(hr60):
    hr60_safe = np.where(np.isnan(hr60), FUTILITY_HR_CENTER, hr60)
    return 1.0 / (1.0 + np.exp(-(FUTILITY_HR_CENTER - hr60_safe) / FUTILITY_HR_SCALE))


def _p_no_announce(m80):
    z = (EVIDENCE_MONTH - m80 - ANNOUNCE_LAG_MEAN) / ANNOUNCE_LAG_SD
    return 1.0 - ndtr(z)


def _p_d72(d):
    return np.exp(-0.5 * ((d - 72) / DEATH_COUNT_SIGMA) ** 2)


def _p_m60_at_M46(m60):
    """Soft Gaussian on calendar month of 60th event ≈ M46."""
    m60_safe = np.where(np.isinf(m60), EVIDENCE_MONTH * 2, m60)
    return np.exp(-0.5 * ((m60_safe - M_60_EVENTS) / M_60_EVENTS_SD) ** 2)


# ====================================================================
# 4.  GRID SWEEP
# ====================================================================
def estimate_grid(bat_grid, pi_grid, res_grid, n_sims=N_SIMS_PER_POINT):
    """
    For every (bat, π, res) grid point estimate
       L     = E[ p_idmc · p_d72 · p_no_announce · p_m60_at_M46 ]
       Psucc = P(observed HR at event 80 ≤ 0.64 | trial reaches event 80)
    """
    nb, npi, nres = len(bat_grid), len(pi_grid), len(res_grid)
    L     = np.zeros((nb, npi, nres))
    Psucc = np.zeros((nb, npi, nres))
    P80   = np.zeros((nb, npi, nres))   # P(trial reaches 80 events at all)

    rng = np.random.default_rng(RNG_SEED)
    total = nb * npi * nres
    done = 0

    for i, bm in enumerate(bat_grid):
        for j, pi in enumerate(pi_grid):
            for k, rm in enumerate(res_grid):
                d72, m60, m80, hr60, hr80, reached = _simulate_batch(bm, rm, pi, n_sims, rng)
                per_trial = (
                    _p_idmc_pass(hr60)
                    * _p_d72(d72)
                    * _p_no_announce(m80)
                    * _p_m60_at_M46(m60)
                )
                L[i, j, k]     = float(np.mean(per_trial))
                P80[i, j, k]   = float(np.mean(reached))
                if reached.any():
                    Psucc[i, j, k] = float(np.mean((hr80[reached] <= HR_THRESHOLD)))

                done += 1
                if done % 100 == 0 or done == total:
                    print(f"  grid {done}/{total}  (bat={bm:.1f}, π={pi:.2f}, res={rm:.0f})  "
                          f"L={L[i,j,k]:.4f}  Psucc={Psucc[i,j,k]:.2f}")
    return L, Psucc, P80


# ====================================================================
# 5.  POSTERIOR + SUMMARIES
# ====================================================================
def trapz_3d(arr, bat_grid, pi_grid, res_grid):
    return np.trapezoid(
        np.trapezoid(np.trapezoid(arr, res_grid, axis=2), pi_grid, axis=1),
        bat_grid, axis=0,
    )


def main():
    print("=" * 72)
    print("  SLS REGAL Phase 3 — Bayesian HR Updating  (v4, cure-mixture)")
    print("=" * 72)
    print(f"  Trial start            : Feb 2021 (NCT04229979)")
    print(f"  Population             : CR2/CRp2 only (per ClinicalTrials.gov)")
    print(f"  Calendar today         : Month {EVIDENCE_MONTH}")
    print(f"  Data cutoffs           : 60 events @ M{M_60_EVENTS} (±{M_60_EVENTS_SD}), "
          f"72 deaths @ M{M_72_DEATHS}")
    print(f"  BAT prior              : N(10, 3) over [{BAT_GRID[0]}, {BAT_GRID[-1]}]")
    print(f"  Cure-fraction prior    : Uniform over [{PI_GRID[0]}, {PI_GRID[-1]}]")
    print(f"  GPS residual mOS prior : Uniform over [{RES_GRID[0]}, {RES_GRID[-1]}]")
    print(f"  Sims per grid point    : {N_SIMS_PER_POINT}")
    print(f"  Total grid points      : {len(BAT_GRID)} × {len(PI_GRID)} × {len(RES_GRID)} "
          f"= {len(BAT_GRID)*len(PI_GRID)*len(RES_GRID)}")
    print("-" * 72)

    bat_prior = build_bat_prior(BAT_GRID)
    pi_prior  = build_pi_prior(PI_GRID)
    res_prior = build_res_prior(RES_GRID)
    prior_3d  = (bat_prior[:, None, None]
                 * pi_prior[None, :, None]
                 * res_prior[None, None, :])

    print("\n  Running grid sweep ...\n")
    L, Psucc, P80 = estimate_grid(BAT_GRID, PI_GRID, RES_GRID)

    posterior = prior_3d * L
    Z = trapz_3d(posterior, BAT_GRID, PI_GRID, RES_GRID)
    posterior /= Z if Z > 0 else 1.0

    p_success = float(trapz_3d(posterior * Psucc, BAT_GRID, PI_GRID, RES_GRID))

    # Marginal posteriors
    post_bat = np.trapezoid(np.trapezoid(posterior, RES_GRID, axis=2), PI_GRID, axis=1)
    post_pi  = np.trapezoid(np.trapezoid(posterior, RES_GRID, axis=2), BAT_GRID, axis=0)
    post_res = np.trapezoid(np.trapezoid(posterior, PI_GRID, axis=1),  BAT_GRID, axis=0)

    def _summary(grid, dist, label, units=""):
        cdf = np.cumsum(dist * np.gradient(grid))
        cdf /= cdf[-1]
        med = float(np.interp(0.50, cdf, grid))
        lo  = float(np.interp(0.05, cdf, grid))
        hi  = float(np.interp(0.95, cdf, grid))
        print(f"    {label:24s}: median {med:.2f}{units}   90% CI [{lo:.2f}, {hi:.2f}]{units}")

    print("\n" + "-" * 72)
    print("  Marginal posteriors")
    print("-" * 72)
    _summary(BAT_GRID, post_bat, "BAT mOS",          " mo")
    _summary(PI_GRID,  post_pi,  "GPS cure fraction π", "")
    _summary(RES_GRID, post_res, "GPS residual mOS", " mo")

    print("\n" + "=" * 72)
    print("  FINAL  (v4, cure-mixture, corrected calendar & population)")
    print("=" * 72)
    print(f"    P(observed HR_80 ≤ 0.64)  : {p_success*100:.1f} %")
    if p_success > 0.85:
        v = "HIGH CONFIDENCE: evidence strongly favours success."
    elif p_success > 0.65:
        v = "LEAN POSITIVE: evidence favours success but uncertainty material."
    elif p_success > 0.45:
        v = "ROUGHLY EVEN: evidence does not strongly distinguish outcomes."
    else:
        v = "LEAN NEGATIVE: public evidence does not support a confident bull case."
    print(f"    ➜  {v}")
    print("=" * 72)

    # ── Plots ────────────────────────────────────────────────────────
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(
        "SLS REGAL Phase 3 — Bayesian HR Updating v4\n"
        "(cure-mixture GPS arm, calendar+population corrections)",
        fontsize=12, fontweight="bold", y=1.02,
    )

    ax = axes[0, 0]
    ax.fill_between(BAT_GRID, post_bat, alpha=0.4, color="#3498db", label="Posterior")
    ax.plot(BAT_GRID, bat_prior, color="#95a5a6", linestyle="--", label="Prior N(10, 3)")
    ax.set_xlabel("BAT median OS (months)")
    ax.set_ylabel("Density")
    ax.set_title("Posterior over BAT mOS")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.2)

    ax = axes[0, 1]
    ax.bar(PI_GRID, post_pi, width=(PI_GRID[1]-PI_GRID[0])*0.8,
           color="#27ae60", alpha=0.7, label="Posterior")
    ax.plot(PI_GRID, pi_prior, color="#95a5a6", linestyle="--", label="Prior Uniform[0, 0.5]")
    ax.set_xlabel("GPS cure fraction π")
    ax.set_ylabel("Density")
    ax.set_title("Posterior over cure fraction")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.2)

    ax = axes[1, 0]
    ax.fill_between(RES_GRID, post_res, alpha=0.4, color="#9b59b6", label="Posterior")
    ax.plot(RES_GRID, res_prior, color="#95a5a6", linestyle="--",
            label=f"Prior Uniform[{RES_GRID[0]:.0f}, {RES_GRID[-1]:.0f}]")
    ax.set_xlabel("GPS residual mOS / non-cured (months)")
    ax.set_ylabel("Density")
    ax.set_title("Posterior over residual GPS mOS")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.2)

    # 2-D heatmap: posterior over (π, BAT mOS) marginalised over residual
    ax = axes[1, 1]
    post_2d = np.trapezoid(posterior, RES_GRID, axis=2)  # (BAT, π)
    im = ax.imshow(
        post_2d.T,
        origin="lower", aspect="auto",
        extent=[BAT_GRID[0], BAT_GRID[-1], PI_GRID[0], PI_GRID[-1]],
        cmap="viridis",
    )
    plt.colorbar(im, ax=ax, label="Joint posterior density")
    ax.set_xlabel("BAT median OS (months)")
    ax.set_ylabel("Cure fraction π")
    ax.set_title("Joint posterior (BAT mOS × π)")

    fig.text(
        0.5, -0.01,
        f"P(observed HR at event 80 ≤ 0.64) = {p_success*100:.1f}%",
        ha="center", fontsize=12, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.5", fc="#fef5e7",
                  ec="#e67e22", alpha=0.95),
    )

    plt.tight_layout()
    plt.savefig("sls_regal_bayesian_v4.png", dpi=150, bbox_inches="tight")
    print("  Plot saved → sls_regal_bayesian_v4.png")


if __name__ == "__main__":
    main()
