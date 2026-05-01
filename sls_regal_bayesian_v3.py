#!/usr/bin/env python3
"""
Bayesian Updating Model v3 — SELLAS Life Sciences (SLS) REGAL Phase 3
=====================================================================

Methodologically corrected version of v2.

Fixes vs v2 (in roughly the order they affect the posterior):

  1. Adds administrative censoring (exponential, median 60 months).
     v2 assumed every patient observed to death — unrealistic for an
     open-label 4+ year trial. ~15-25% censoring is typical.

  2. Wider, less-informative control-median prior.
       v2:  N(9, 2)  over [5, 15]   — too low and too tight; ignores
              QUAZAR-AML-001 (NEJM 2020) where the placebo arm in AML
              maintenance had median OS 14.8 months.
       v3:  N(12, 3) over [6, 20]   — centered ~2-3 mo below QUAZAR
              to allow for REGAL's CR2 inclusion + uncertainty about
              modern BAT (HMA, venetoclax-based regimens).

  3. Soft m80 likelihood with explicit operational-delay model.
       v2:  hard indicator m80 >= 52
       v3:  P(no announcement by M52 | m80 = m)
              = P(m + lag > 52)  with lag ~ Normal(2.5, 1.5) months
            (data-lock + DSMB + sponsor PR pipeline)

  4. Soft futility likelihood (logistic in observed HR).
       v2:  hard indicator hr60 < 0.90
       v3:  logistic((1.00 - hr60) / 0.15)
            Real futility rules use conditional power, not a fixed HR
            cutoff; 0.90 was one specific guess.

  5. Single joint likelihood over all three pieces of evidence.
       v2:  posterior  ∝  prior × L1(IDMC) × L_joint(deaths, delay)
            — multiplies likelihoods that share the same death process
       v3:  posterior  ∝  prior × L_all(IDMC, deaths, delay)
            — expectation of the *product* over each MC trial, so
              inter-evidence correlation is preserved automatically.

  6. Wider death-count Gaussian kernel: σ = 5  (was 2.5).

  7. 3,000 MC sims per grid point  (was 1,000), and the simulator is
     vectorised across trials so wall-clock is comparable to v2.

What is *still* not modeled (each would further temper optimism):
  • Non-proportional hazards in the treatment arm (immunotherapy)
  • Crossover from BAT to other active therapies (open-label trial)
  • Site-level dropout heterogeneity (e.g., COVID-era, war-zone sites)
  • Stratification by CR1 vs CR2 (REGAL pools both)
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import lognorm, norm
from scipy.special import ndtr

# Trial design constants (mirror sls_regal_simulator.py — kept inline so this
# file is standalone and works regardless of the simulator file's Python
# version requirements).
N_CONTROL = 64
N_TREATMENT = 63
ENROLLMENT_END = 26          # months  (Jan 2022 → Mar 2024)
TARGET_EVENTS = 80
HR_THRESHOLD = 0.64          # observed HR below which log-rank p < 0.05

# ──────────────────────────────────────────────────────────────────────
# CONFIGURATION
# ──────────────────────────────────────────────────────────────────────

# Survival shapes
CONTROL_SHAPE = 0.85          # Weibull k for BAT arm (heterogeneous)
TREATMENT_SHAPE = 1.0         # Exponential for GPS arm

# Censoring (administrative dropout, lost-to-follow-up, withdrawal of consent)
# Exponential with median 60 months → ~17% censoring at ctrl median 12 mo.
CENSORING_MEDIAN_MONTHS = 60.0
CENSORING_HAZARD_RATE = np.log(2.0) / CENSORING_MEDIAN_MONTHS

# Control-median grid + prior
CTRL_MEDIAN_MIN = 6.0
CTRL_MEDIAN_MAX = 20.0
CTRL_MEDIAN_STEPS = 15
CTRL_PRIOR_LOC = 12.0
CTRL_PRIOR_SCALE = 3.0

# Evidence constants
OBSERVED_DEATHS_BY_478 = 72
DEATH_COUNT_SIGMA = 5.0       # Gaussian kernel bandwidth (was 2.5 in v2)

FUTILITY_EVENT_COUNT = 60
FUTILITY_HR_CENTER = 1.00     # 50/50 pass-prob at this observed interim HR
FUTILITY_HR_SCALE = 0.15      # logistic transition width

EVIDENCE_MONTH = 52           # current calendar month (April 2026)
ANNOUNCE_LAG_MEAN = 2.5       # months from event-80 to public announcement
ANNOUNCE_LAG_SD = 1.5

# Bayesian grid + sims
HR_MIN, HR_MAX = 0.10, 1.20
HR_STEPS = 100
N_SIMS_PER_POINT = 3000       # 3x v2; vectorised so still fast
RNG_SEED = 2026

# Accrual: 50/50 prior over uniform vs back-loaded (Beta(5,1))
ACCRUAL_BACKLOADED_PROB = 0.5


# ====================================================================
# 1.  PRIORS
# ====================================================================
def build_hr_prior(hr_grid):
    """Sceptical LogNormal HR prior, mode ≈ 0.80 (unchanged from v2)."""
    sigma = 0.35
    mu = np.log(0.80) + sigma ** 2
    prior = lognorm.pdf(hr_grid, s=sigma, scale=np.exp(mu))
    prior /= np.trapezoid(prior, hr_grid)
    return prior


def build_ctrl_prior(ctrl_grid):
    """Wider control-median prior: N(12, 3) over [6, 20]."""
    prior = norm.pdf(ctrl_grid, loc=CTRL_PRIOR_LOC, scale=CTRL_PRIOR_SCALE)
    prior /= np.trapezoid(prior, ctrl_grid)
    return prior


# ====================================================================
# 2.  VECTORISED SIMULATION (n_sims trials in parallel)
# ====================================================================
def _simulate_batch(control_median, drug_median, n_sims, rng):
    """
    Run n_sims trials in parallel.  Returns three arrays of shape (n_sims,):

      d478  — observed death count by Month 47.8
      m80   — calendar month of 80th observed death (np.inf if not reached)
      hr60  — person-time HR at the 60th observed death (np.nan if <60)
    """
    # Per-trial accrual choice (uniform vs back-loaded)
    backloaded = rng.random(n_sims) < ACCRUAL_BACKLOADED_PROB

    # Generate both candidate accrual draws and pick per-trial
    u_c = rng.uniform(0.0, 1.0, size=(n_sims, N_CONTROL))
    u_t = rng.uniform(0.0, 1.0, size=(n_sims, N_TREATMENT))
    b_c = rng.beta(5.0, 1.0, size=(n_sims, N_CONTROL))
    b_t = rng.beta(5.0, 1.0, size=(n_sims, N_TREATMENT))
    raw_c = np.where(backloaded[:, None], b_c, u_c)
    raw_t = np.where(backloaded[:, None], b_t, u_t)
    entry_c = ENROLLMENT_END * raw_c
    entry_t = ENROLLMENT_END * raw_t

    # Survival times — Weibull(k, λ) with λ chosen so median = requested
    ctrl_scale = control_median / (np.log(2.0) ** (1.0 / CONTROL_SHAPE))
    trt_scale = drug_median / (np.log(2.0) ** (1.0 / TREATMENT_SHAPE))
    surv_c = ctrl_scale * rng.weibull(CONTROL_SHAPE, size=(n_sims, N_CONTROL))
    surv_t = trt_scale * rng.weibull(TREATMENT_SHAPE, size=(n_sims, N_TREATMENT))

    # Independent censoring times
    cens_c = rng.exponential(scale=1.0 / CENSORING_HAZARD_RATE,
                             size=(n_sims, N_CONTROL))
    cens_t = rng.exponential(scale=1.0 / CENSORING_HAZARD_RATE,
                             size=(n_sims, N_TREATMENT))

    # Observed event = first of (death, censor); is_death True iff death first
    obs_c = np.minimum(surv_c, cens_c)
    obs_t = np.minimum(surv_t, cens_t)
    is_death_c = surv_c <= cens_c
    is_death_t = surv_t <= cens_t

    # Calendar event times
    cal_c = entry_c + obs_c
    cal_t = entry_t + obs_t

    # Pool only deaths (censoring events excluded). Use np.inf for non-deaths
    # so they sort to the end and never enter a "kth death" lookup.
    deaths_c = np.where(is_death_c, cal_c, np.inf)
    deaths_t = np.where(is_death_t, cal_t, np.inf)
    pooled_deaths = np.concatenate([deaths_c, deaths_t], axis=1)
    pooled_sorted = np.sort(pooled_deaths, axis=1)

    # Deaths by Month 47.8
    d478 = np.sum(pooled_deaths <= 47.8, axis=1)

    # Month of 80th death — np.inf if fewer than 80 deaths
    m80 = pooled_sorted[:, TARGET_EVENTS - 1]

    # Person-time HR at 60th death
    cutoff_60 = pooled_sorted[:, FUTILITY_EVENT_COUNT - 1]
    cutoff_2d = cutoff_60[:, None]                      # broadcast (n_sims, 1)
    valid_60 = ~np.isinf(cutoff_60)

    # Deaths in each arm at cutoff
    d_c = np.sum(is_death_c & (cal_c <= cutoff_2d), axis=1)
    d_t = np.sum(is_death_t & (cal_t <= cutoff_2d), axis=1)

    # Person-time at risk in each arm (zero for not-yet-entered patients)
    end_c = np.minimum(cal_c, cutoff_2d)
    end_t = np.minimum(cal_t, cutoff_2d)
    pt_c = np.sum(np.maximum(0.0, end_c - entry_c), axis=1)
    pt_t = np.sum(np.maximum(0.0, end_t - entry_t), axis=1)

    safe = valid_60 & (d_c > 0) & (pt_c > 0) & (pt_t > 0)
    pt_c_s = np.where(safe, pt_c, 1.0)
    pt_t_s = np.where(safe, pt_t, 1.0)
    d_c_s = np.where(safe, d_c, 1)
    rate_c = d_c_s / pt_c_s
    rate_t = d_t / pt_t_s
    hr60 = np.where(safe & (rate_c > 0), rate_t / np.where(rate_c > 0, rate_c, 1.0), np.nan)

    return d478, m80, hr60


# ====================================================================
# 3.  SOFT LIKELIHOOD COMPONENTS  (vectorised)
# ====================================================================
def _p_idmc_pass(hr60):
    """P(IDMC let trial continue | observed person-time HR at event 60).

    Logistic centered at HR=1.00; nan trials (didn't reach 60 events)
    are scored at the centre (0.5)."""
    hr60_safe = np.where(np.isnan(hr60), FUTILITY_HR_CENTER, hr60)
    z = (FUTILITY_HR_CENTER - hr60_safe) / FUTILITY_HR_SCALE
    return 1.0 / (1.0 + np.exp(-z))


def _p_no_announce(m80):
    """P(no public announcement by EVIDENCE_MONTH | event 80 occurred at m80).

    announcement_time = m80 + lag,  lag ~ Normal(μ, σ).
    P(announce > today)  =  1 - Φ((today - m80 - μ) / σ)."""
    z = (EVIDENCE_MONTH - m80 - ANNOUNCE_LAG_MEAN) / ANNOUNCE_LAG_SD
    # ndtr handles ±inf cleanly: ndtr(-inf) → 0, ndtr(+inf) → 1
    return 1.0 - ndtr(z)


def _p_death_count(d478):
    """Gaussian kernel on observed death count, σ = 5."""
    return np.exp(-0.5 * ((d478 - OBSERVED_DEATHS_BY_478) / DEATH_COUNT_SIGMA) ** 2)


# ====================================================================
# 4.  JOINT LIKELIHOOD GRID
# ====================================================================
def estimate_joint_likelihood(hr_grid, ctrl_grid, n_sims=N_SIMS_PER_POINT):
    """
    For each (HR, control_median), estimate

      L_all = E_sim [ p_idmc(hr60) · p_death_count(d478) · p_no_announce(m80) ]

    The product *inside* the expectation is what makes this a correct joint
    likelihood — correlations between (hr60, d478, m80) come for free from
    the simulator.
    """
    n_hr, n_ctrl = len(hr_grid), len(ctrl_grid)
    L = np.zeros((n_hr, n_ctrl))

    rng = np.random.default_rng(RNG_SEED)
    total = n_hr * n_ctrl
    done = 0

    for i, hr in enumerate(hr_grid):
        for j, ctrl_med in enumerate(ctrl_grid):
            drug_median = ctrl_med / hr
            d478, m80, hr60 = _simulate_batch(ctrl_med, drug_median, n_sims, rng)
            per_trial_L = _p_idmc_pass(hr60) * _p_death_count(d478) * _p_no_announce(m80)
            L[i, j] = float(np.mean(per_trial_L))

            done += 1
            if done % 100 == 0 or done == total:
                print(f"  L grid: {done}/{total}  "
                      f"(HR={hr:.3f}, ctrl={ctrl_med:.1f}, L={L[i,j]:.4f})")
    return L


# ====================================================================
# 5.  MARGINALISE & UPDATE
# ====================================================================
def marginalise_ctrl(L_2d, ctrl_grid, ctrl_prior):
    return np.trapezoid(L_2d * ctrl_prior[np.newaxis, :], ctrl_grid, axis=1)


def bayesian_update(prior, likelihood, hr_grid):
    posterior = prior * likelihood
    area = np.trapezoid(posterior, hr_grid)
    if area > 0:
        posterior /= area
    return posterior


# ====================================================================
# 6.  SUMMARY
# ====================================================================
def summarise(dist, hr_grid, label=""):
    cdf = np.cumsum(dist * np.diff(np.concatenate([[hr_grid[0]], hr_grid])))
    cdf /= cdf[-1]
    median = float(np.interp(0.50, cdf, hr_grid))
    mean = float(np.trapezoid(hr_grid * dist, hr_grid))
    ci_lo = float(np.interp(0.05, cdf, hr_grid))
    ci_hi = float(np.interp(0.95, cdf, hr_grid))
    p_ok = float(np.trapezoid(
        dist[hr_grid <= HR_THRESHOLD], hr_grid[hr_grid <= HR_THRESHOLD]
    ))
    print(f"\n  {label}")
    print(f"    Posterior median HR    : {median:.3f}")
    print(f"    Posterior mean   HR    : {mean:.3f}")
    print(f"    90% credible interval  : [{ci_lo:.3f}, {ci_hi:.3f}]")
    print(f"    P(HR ≤ {HR_THRESHOLD})          : {p_ok*100:.1f} %")
    return median, mean, ci_lo, ci_hi, p_ok


# ====================================================================
# 7.  SENSITIVITY HOOK  (re-run with v2 priors for back-compatibility)
# ====================================================================
def run_with_overrides(label, *, ctrl_loc, ctrl_scale, ctrl_min, ctrl_max,
                       cens_median, dc_sigma, fut_center, fut_scale,
                       lag_mean, lag_sd, n_sims, hr_grid):
    """One-off run for sensitivity comparison.  Returns p_success."""
    global CTRL_PRIOR_LOC, CTRL_PRIOR_SCALE, CTRL_MEDIAN_MIN, CTRL_MEDIAN_MAX
    global CENSORING_HAZARD_RATE, DEATH_COUNT_SIGMA
    global FUTILITY_HR_CENTER, FUTILITY_HR_SCALE
    global ANNOUNCE_LAG_MEAN, ANNOUNCE_LAG_SD

    saved = (
        CTRL_PRIOR_LOC, CTRL_PRIOR_SCALE, CTRL_MEDIAN_MIN, CTRL_MEDIAN_MAX,
        CENSORING_HAZARD_RATE, DEATH_COUNT_SIGMA,
        FUTILITY_HR_CENTER, FUTILITY_HR_SCALE,
        ANNOUNCE_LAG_MEAN, ANNOUNCE_LAG_SD,
    )
    CTRL_PRIOR_LOC, CTRL_PRIOR_SCALE = ctrl_loc, ctrl_scale
    CTRL_MEDIAN_MIN, CTRL_MEDIAN_MAX = ctrl_min, ctrl_max
    CENSORING_HAZARD_RATE = (np.log(2.0) / cens_median) if cens_median > 0 else 1e-12
    DEATH_COUNT_SIGMA = dc_sigma
    FUTILITY_HR_CENTER, FUTILITY_HR_SCALE = fut_center, fut_scale
    ANNOUNCE_LAG_MEAN, ANNOUNCE_LAG_SD = lag_mean, lag_sd

    ctrl_grid = np.linspace(CTRL_MEDIAN_MIN, CTRL_MEDIAN_MAX, CTRL_MEDIAN_STEPS)
    hr_prior = build_hr_prior(hr_grid)
    ctrl_prior = build_ctrl_prior(ctrl_grid)
    L_2d = estimate_joint_likelihood(hr_grid, ctrl_grid, n_sims=n_sims)
    L_marg = marginalise_ctrl(L_2d, ctrl_grid, ctrl_prior)
    posterior = bayesian_update(hr_prior, L_marg, hr_grid)
    print(f"\n  ── Sensitivity: {label} ──")
    summarise(posterior, hr_grid, label)

    (
        CTRL_PRIOR_LOC, CTRL_PRIOR_SCALE, CTRL_MEDIAN_MIN, CTRL_MEDIAN_MAX,
        CENSORING_HAZARD_RATE, DEATH_COUNT_SIGMA,
        FUTILITY_HR_CENTER, FUTILITY_HR_SCALE,
        ANNOUNCE_LAG_MEAN, ANNOUNCE_LAG_SD,
    ) = saved
    return posterior


# ====================================================================
# 8.  MAIN
# ====================================================================
def main():
    print("=" * 72)
    print("  SLS REGAL Phase 3 — Bayesian HR Updating  (v3, methodology-corrected)")
    print("=" * 72)
    print(f"  Control prior          : N({CTRL_PRIOR_LOC}, {CTRL_PRIOR_SCALE}) "
          f"over [{CTRL_MEDIAN_MIN}, {CTRL_MEDIAN_MAX}]")
    print(f"  Censoring              : Exp(median {CENSORING_MEDIAN_MONTHS:.0f} mo)")
    print(f"  Futility likelihood    : logistic(center={FUTILITY_HR_CENTER}, "
          f"scale={FUTILITY_HR_SCALE})")
    print(f"  Announce-lag model     : Normal({ANNOUNCE_LAG_MEAN}, {ANNOUNCE_LAG_SD}) months")
    print(f"  Death-count σ          : {DEATH_COUNT_SIGMA}")
    print(f"  HR grid                : [{HR_MIN}, {HR_MAX}]  ({HR_STEPS} steps)")
    print(f"  Ctrl-median grid       : [{CTRL_MEDIAN_MIN}, {CTRL_MEDIAN_MAX}]  "
          f"({CTRL_MEDIAN_STEPS} steps)")
    print(f"  MC sims / grid pt      : {N_SIMS_PER_POINT}")
    print("-" * 72)

    hr_grid = np.linspace(HR_MIN, HR_MAX, HR_STEPS)
    ctrl_grid = np.linspace(CTRL_MEDIAN_MIN, CTRL_MEDIAN_MAX, CTRL_MEDIAN_STEPS)

    print("\n  [Step 0] Building priors ...")
    hr_prior = build_hr_prior(hr_grid)
    ctrl_prior = build_ctrl_prior(ctrl_grid)
    summarise(hr_prior, hr_grid, "HR PRIOR (LogNormal, mode ≈ 0.80)")

    total = HR_STEPS * CTRL_MEDIAN_STEPS * N_SIMS_PER_POINT
    print(f"\n  [Step 1] Estimating joint likelihood "
          f"({HR_STEPS}×{CTRL_MEDIAN_STEPS}×{N_SIMS_PER_POINT} = {total:,} sims)\n")
    L_2d = estimate_joint_likelihood(hr_grid, ctrl_grid)

    print("\n  Marginalising over control median ...")
    L_marg = marginalise_ctrl(L_2d, ctrl_grid, ctrl_prior)

    print("\n" + "-" * 72)
    print("  Bayesian Update  (single joint over IDMC + 72 deaths + delay)")
    print("-" * 72)
    posterior = bayesian_update(hr_prior, L_marg, hr_grid)
    median_hr, mean_hr, ci_lo, ci_hi, p_success = summarise(
        posterior, hr_grid,
        "After joint evidence (IDMC pass + 72 deaths + no-announce-by-M52)"
    )

    print("\n" + "=" * 72)
    print("  FINAL INTERPRETATION  (v3)")
    print("=" * 72)
    print(f"    Posterior median HR    : {median_hr:.3f}")
    print(f"    90% credible interval  : [{ci_lo:.3f}, {ci_hi:.3f}]")
    print(f"    P(trial success)       : {p_success*100:.1f} %")
    if p_success > 0.85:
        verdict = "HIGH CONFIDENCE: evidence strongly favours success."
    elif p_success > 0.65:
        verdict = "LEAN POSITIVE: evidence favours success but uncertainty material."
    elif p_success > 0.45:
        verdict = "ROUGHLY EVEN: evidence does not strongly distinguish outcomes."
    else:
        verdict = "LEAN NEGATIVE: public evidence does not support a confident bull case."
    print(f"    ➜  {verdict}")
    print("=" * 72)

    # ── Plot ──
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    fig.suptitle(
        "SLS REGAL Phase 3 — Bayesian HR Updating v3\n"
        "(censoring + wider ctrl prior + soft futility/announce + joint likelihood)",
        fontsize=12, fontweight="bold", y=1.04,
    )
    colors = {"prior": "#95a5a6", "post": "#27ae60", "vline": "#e74c3c"}

    ax = axes[0]
    ax.fill_between(hr_grid, hr_prior, alpha=0.25, color=colors["prior"], label="Prior")
    ax.plot(hr_grid, hr_prior, color=colors["prior"], linewidth=1.5, linestyle="--")
    ax.fill_between(hr_grid, posterior, alpha=0.45, color=colors["post"],
                    label="Posterior")
    ax.plot(hr_grid, posterior, color=colors["post"], linewidth=2)
    ax.fill_between(
        hr_grid[hr_grid <= HR_THRESHOLD],
        posterior[hr_grid <= HR_THRESHOLD],
        alpha=0.30, color=colors["post"],
    )
    ax.axvline(HR_THRESHOLD, color=colors["vline"], linestyle="--", linewidth=1.5,
               label=f"HR = {HR_THRESHOLD} (success)")
    ax.set_title("v3 Prior → Posterior", fontsize=11, fontweight="bold")
    ax.set_xlabel("Hazard Ratio (HR)")
    ax.set_ylabel("Probability density")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.2)
    ax.text(
        0.03, 0.95,
        f"Posterior median: {median_hr:.3f}\n"
        f"90% CI: [{ci_lo:.3f}, {ci_hi:.3f}]\n"
        f"P(HR ≤ {HR_THRESHOLD}): {p_success*100:.1f}%",
        transform=ax.transAxes, fontsize=9, va="top",
        bbox=dict(boxstyle="round,pad=0.4", fc="white",
                  ec=colors["post"], alpha=0.9),
    )

    ax = axes[1]
    Ln = L_marg / (L_marg.max() + 1e-12)
    ax.plot(hr_grid, Ln, color=colors["post"], linewidth=2,
            label="Joint L_all (normalised)")
    ax.axvline(HR_THRESHOLD, color=colors["vline"], linestyle="--", linewidth=1.5,
               label=f"HR = {HR_THRESHOLD}")
    ax.set_title("Marginalised joint likelihood", fontsize=11, fontweight="bold")
    ax.set_xlabel("Hazard Ratio (HR)")
    ax.set_ylabel("Relative likelihood")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.2)

    plt.tight_layout()
    plt.savefig("sls_regal_bayesian_v3.png", dpi=150, bbox_inches="tight")
    print("  Plot saved → sls_regal_bayesian_v3.png")


if __name__ == "__main__":
    main()
