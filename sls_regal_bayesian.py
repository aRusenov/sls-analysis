#!/usr/bin/env python3
"""
Bayesian Updating Model v2 — SELLAS Life Sciences (SLS) REGAL Phase 3
=====================================================================

Companion to:  sls_regal_simulator.py  (Monte Carlo engine)

Purpose
-------
Starting from a sceptical prior over possible Hazard Ratios, update
the belief distribution with publicly available evidence:

  Evidence 1 — IDMC passed pre-specified futility at 60 events (Jan 2025)
  Evidence 2 — JOINT: 72 deaths by Month 47.8 (Dec 2025) AND the trial
               has not reached 80 events by Month 52 (April 2026).
               Treated as a single joint observation to avoid
               double-counting correlated evidence.

Methodological improvements over v1:
  • Person-time HR at interim (not crude event ratio)
  • Joint likelihood for death count + delay (no double-counting)
  • Control median marginalised out (not fixed)
  • Gaussian kernel for death-count likelihood (not rectangular ±5)
  • Accrual uncertainty (50/50 uniform vs back-loaded)
  • Extended HR grid to 0.10
  • 1000 MC sims per grid point

Author: Antigravity (auto-generated)
Date:   2026-04-28
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import lognorm, norm

from sls_regal_simulator import (
    generate_entry_times,
    simulate_survival,
    N_CONTROL, N_TREATMENT,
    TARGET_EVENTS,
    HR_THRESHOLD,
)

# ──────────────────────────────────────────────────────────────────────
# ██  CONFIGURATION  ██
# ──────────────────────────────────────────────────────────────────────

# Control arm: marginalise over a range of possible BAT medians
CTRL_MEDIAN_MIN   = 5.0
CTRL_MEDIAN_MAX   = 15.0
CTRL_MEDIAN_STEPS = 10
CONTROL_SHAPE     = 0.85       # Weibull k for BAT arm

# Evidence constants
OBSERVED_DEATHS_BY_478 = 72
DEATH_COUNT_SIGMA      = 2.5    # Gaussian kernel bandwidth
FUTILITY_EVENT_COUNT   = 60
FUTILITY_HR_CUTOFF     = 0.90   # Approximate (true boundary unknown)
EVIDENCE_MONTH_FLOOR   = 52     # 80th event not reached by Month 52

# Bayesian grid
HR_MIN, HR_MAX = 0.10, 1.20
HR_STEPS       = 100
N_SIMS_PER_POINT = 1000
RNG_SEED       = 2026

# Accrual: 50/50 prior over uniform vs back-loaded
ACCRUAL_BACKLOADED_PROB = 0.5


# ====================================================================
# 1.  PRIOR DISTRIBUTIONS
# ====================================================================
def build_hr_prior(hr_grid):
    """Sceptical prior over HR: LogNormal with mode ≈ 0.80."""
    sigma = 0.35
    mu = np.log(0.80) + sigma ** 2
    prior = lognorm.pdf(hr_grid, s=sigma, scale=np.exp(mu))
    prior /= np.trapz(prior, hr_grid)
    return prior


def build_ctrl_prior(ctrl_grid):
    """
    Weakly informative prior over control median OS.
    Centred at 9 months (SOTA BAT ~8m; 12-14m is conservative).
    """
    prior = norm.pdf(ctrl_grid, loc=9.0, scale=2.0)
    prior /= np.trapz(prior, ctrl_grid)
    return prior


# ====================================================================
# 2.  SINGLE-TRIAL SIMULATION
# ====================================================================
def _simulate_one(control_median, drug_median, rng):
    """
    Run one trial.  Returns (deaths_by_478, month_80, hr_at_60).
    hr_at_60 is a proper person-time-based HR.
    """
    backloaded = rng.random() < ACCRUAL_BACKLOADED_PROB

    entry_ctrl = generate_entry_times(N_CONTROL, backloaded=backloaded, rng=rng)
    entry_trt  = generate_entry_times(N_TREATMENT, backloaded=backloaded, rng=rng)

    surv_ctrl = simulate_survival(N_CONTROL, control_median, shape=CONTROL_SHAPE, rng=rng)
    surv_trt  = simulate_survival(N_TREATMENT, drug_median, shape=1.0, rng=rng)

    death_ctrl = entry_ctrl + surv_ctrl
    death_trt  = entry_trt  + surv_trt

    all_deaths = np.concatenate([death_ctrl, death_trt])
    deaths_sorted = np.sort(all_deaths)

    # Deaths by Month 47.8
    deaths_by_478 = int(np.sum(deaths_sorted <= 47.8))

    # Month of 80th event
    month_80 = deaths_sorted[TARGET_EVENTS - 1] if len(deaths_sorted) >= TARGET_EVENTS else np.inf

    # Person-time HR at 60th event
    hr_at_60 = np.nan
    if len(deaths_sorted) >= FUTILITY_EVENT_COUNT:
        cutoff_60 = deaths_sorted[FUTILITY_EVENT_COUNT - 1]

        mask_c = death_ctrl <= cutoff_60
        mask_t = death_trt  <= cutoff_60
        d_c, d_t = mask_c.sum(), mask_t.sum()

        pt_c = np.sum(np.minimum(death_ctrl, cutoff_60) - entry_ctrl)
        pt_t = np.sum(np.minimum(death_trt,  cutoff_60) - entry_trt)

        if d_c > 0 and pt_c > 0 and pt_t > 0:
            hr_at_60 = (d_t / pt_t) / (d_c / pt_c)

    return deaths_by_478, month_80, hr_at_60


# ====================================================================
# 3.  LIKELIHOOD ESTIMATION (2D grid: HR × control_median)
# ====================================================================
def estimate_likelihoods_2d(hr_grid, ctrl_grid, n_sims=N_SIMS_PER_POINT):
    """
    For each (HR, ctrl_median), estimate:
      L1:      P(IDMC passes futility | HR, ctrl_med)
      L_joint: P(deaths ≈ 72 by M47.8 AND month_80 ≥ 52 | HR, ctrl_med)

    Returns L1, L_joint each of shape (n_hr, n_ctrl).
    """
    n_hr, n_ctrl = len(hr_grid), len(ctrl_grid)
    L1 = np.zeros((n_hr, n_ctrl))
    L_joint = np.zeros((n_hr, n_ctrl))

    rng = np.random.default_rng(RNG_SEED)
    total = n_hr * n_ctrl
    done = 0

    for i, hr in enumerate(hr_grid):
        for j, ctrl_med in enumerate(ctrl_grid):
            drug_median = ctrl_med / hr
            fut_count = 0
            jw = 0.0

            for _ in range(n_sims):
                d478, m80, hr60 = _simulate_one(ctrl_med, drug_median, rng)

                # Evidence 1: proper person-time HR at interim
                if not np.isnan(hr60) and hr60 < FUTILITY_HR_CUTOFF:
                    fut_count += 1

                # Joint evidence: Gaussian kernel on death count × binary delay
                w = np.exp(-0.5 * ((d478 - OBSERVED_DEATHS_BY_478) / DEATH_COUNT_SIGMA) ** 2)
                if m80 >= EVIDENCE_MONTH_FLOOR:
                    jw += w

            L1[i, j] = fut_count / n_sims
            L_joint[i, j] = jw / n_sims

            done += 1
            if done % 50 == 0 or done == total:
                print(f"  Likelihood grid: {done}/{total}  "
                      f"(HR={hr:.3f}, ctrl={ctrl_med:.1f})")

    return L1, L_joint


# ====================================================================
# 4.  MARGINALISE OVER CONTROL MEDIAN
# ====================================================================
def marginalise_ctrl(L_2d, ctrl_grid, ctrl_prior):
    """Integrate out the control-median dimension."""
    return np.trapz(L_2d * ctrl_prior[np.newaxis, :], ctrl_grid, axis=1)


# ====================================================================
# 5.  BAYESIAN UPDATING
# ====================================================================
def bayesian_update(prior, likelihood, hr_grid):
    """Multiply prior by likelihood, re-normalise."""
    posterior = prior * likelihood
    area = np.trapz(posterior, hr_grid)
    if area > 0:
        posterior /= area
    return posterior


# ====================================================================
# 6.  SUMMARY STATISTICS
# ====================================================================
def summarise(dist, hr_grid, label=""):
    cdf = np.cumsum(dist * np.diff(np.concatenate([[hr_grid[0]], hr_grid])))
    cdf /= cdf[-1]

    median = np.interp(0.50, cdf, hr_grid)
    mean   = np.trapz(hr_grid * dist, hr_grid)
    ci_lo  = np.interp(0.05, cdf, hr_grid)
    ci_hi  = np.interp(0.95, cdf, hr_grid)
    p_success = np.trapz(dist[hr_grid <= HR_THRESHOLD], hr_grid[hr_grid <= HR_THRESHOLD])

    print(f"\n  {label}")
    print(f"    Posterior median HR          : {median:.3f}")
    print(f"    Posterior mean  HR           : {mean:.3f}")
    print(f"    90% credible interval        : [{ci_lo:.3f},  {ci_hi:.3f}]")
    print(f"    P(HR ≤ {HR_THRESHOLD})                : {p_success*100:.1f} %")
    return median, mean, ci_lo, ci_hi, p_success


# ====================================================================
# 7.  MAIN
# ====================================================================
def main():
    print("=" * 70)
    print("  SLS REGAL Phase 3 — Bayesian HR Updating (v2, corrected)")
    print("=" * 70)
    print(f"  Control median prior : N(9.0, 2.0) over [{CTRL_MEDIAN_MIN}, {CTRL_MEDIAN_MAX}]")
    print(f"  Control Weibull k    : {CONTROL_SHAPE}")
    print(f"  Accrual prior        : 50/50 uniform vs back-loaded")
    print(f"  HR grid              : [{HR_MIN:.2f}, {HR_MAX:.2f}]  ({HR_STEPS} steps)")
    print(f"  Ctrl median grid     : [{CTRL_MEDIAN_MIN}, {CTRL_MEDIAN_MAX}]  ({CTRL_MEDIAN_STEPS} steps)")
    print(f"  MC sims per point    : {N_SIMS_PER_POINT}")
    print("-" * 70)

    hr_grid   = np.linspace(HR_MIN, HR_MAX, HR_STEPS)
    ctrl_grid = np.linspace(CTRL_MEDIAN_MIN, CTRL_MEDIAN_MAX, CTRL_MEDIAN_STEPS)

    # ── Priors ──
    print("\n  [Step 0] Building priors ...")
    hr_prior   = build_hr_prior(hr_grid)
    ctrl_prior = build_ctrl_prior(ctrl_grid)
    summarise(hr_prior, hr_grid, "HR PRIOR (LogNormal, mode ≈ 0.80)")

    # ── Likelihoods ──
    total = HR_STEPS * CTRL_MEDIAN_STEPS * N_SIMS_PER_POINT
    print(f"\n  [Steps 1-2] Estimating likelihoods ...")
    print(f"    ({HR_STEPS} × {CTRL_MEDIAN_STEPS} × {N_SIMS_PER_POINT} = {total:,} simulations)\n")
    L1_2d, Lj_2d = estimate_likelihoods_2d(hr_grid, ctrl_grid)

    # ── Marginalise over control median ──
    print("\n  Marginalising over control median ...")
    L1_marg = marginalise_ctrl(L1_2d, ctrl_grid, ctrl_prior)
    Lj_marg = marginalise_ctrl(Lj_2d, ctrl_grid, ctrl_prior)

    # ── Bayesian updates ──
    print("\n" + "-" * 70)
    print("  Bayesian Updates (marginalised over control median)")
    print("-" * 70)

    post1 = bayesian_update(hr_prior, L1_marg, hr_grid)
    summarise(post1, hr_grid, "After Evidence 1: IDMC futility pass (60 events)")

    post_final = bayesian_update(post1, Lj_marg, hr_grid)
    stats = summarise(
        post_final, hr_grid,
        f"After Evidence 2 (joint): 72 deaths by M47.8 + 80th event ≥ M{EVIDENCE_MONTH_FLOOR}"
    )

    # ── Interpretation ──
    median_hr, mean_hr, ci_lo, ci_hi, p_success = stats
    print("\n" + "=" * 70)
    print("  FINAL INTERPRETATION")
    print("=" * 70)
    print(f"    Posterior median HR  : {median_hr:.3f}")
    print(f"    90% credible interval: [{ci_lo:.3f},  {ci_hi:.3f}]")
    print(f"    P(trial success)     : {p_success*100:.1f} %")
    if p_success > 0.85:
        print("    ➜  HIGH CONFIDENCE: Evidence strongly favours a successful readout.")
    elif p_success > 0.60:
        print("    ➜  MODERATE CONFIDENCE: Evidence favours success but uncertainty remains.")
    else:
        print("    ➜  LOW CONFIDENCE: Evidence does not strongly favour either outcome.")
    print("=" * 70)

    # ================================================================
    #  PLOTS — 4-panel figure
    # ================================================================
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(
        "SLS REGAL Phase 3 — Bayesian HR Updating v2\n"
        "(marginalised over control median & accrual; joint death+delay likelihood)",
        fontsize=12, fontweight="bold", y=1.03,
    )

    colors = {
        "prior": "#95a5a6", "post1": "#3498db",
        "final": "#27ae60", "vline": "#e74c3c",
    }

    # Panel 1: Prior → after IDMC
    ax = axes[0, 0]
    ax.fill_between(hr_grid, hr_prior, alpha=0.25, color=colors["prior"], label="Prior")
    ax.plot(hr_grid, hr_prior, color=colors["prior"], linewidth=1.5, linestyle="--")
    ax.fill_between(hr_grid, post1, alpha=0.45, color=colors["post1"],
                    label="After IDMC futility pass")
    ax.plot(hr_grid, post1, color=colors["post1"], linewidth=2)
    ax.axvline(HR_THRESHOLD, color=colors["vline"], linestyle="--", linewidth=1.5,
               label=f"HR = {HR_THRESHOLD}")
    ax.set_title("Update 1: IDMC Futility Pass (person-time HR)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Probability Density", fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.2)

    # Panel 2: After IDMC → after joint evidence
    ax = axes[0, 1]
    ax.fill_between(hr_grid, post1, alpha=0.25, color=colors["post1"], label="After IDMC pass")
    ax.plot(hr_grid, post1, color=colors["post1"], linewidth=1.5, linestyle="--")
    ax.fill_between(hr_grid, post_final, alpha=0.45, color=colors["final"],
                    label=f"Joint: 72 deaths + M{EVIDENCE_MONTH_FLOOR} delay")
    ax.plot(hr_grid, post_final, color=colors["final"], linewidth=2)
    ax.axvline(HR_THRESHOLD, color=colors["vline"], linestyle="--", linewidth=1.5,
               label=f"HR = {HR_THRESHOLD}")
    ax.set_title("Update 2: Joint Death Count + Delay", fontsize=11, fontweight="bold")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.2)

    # Panel 3: Marginalised likelihoods
    ax = axes[1, 0]
    l1n = L1_marg / (L1_marg.max() + 1e-12)
    ljn = Lj_marg / (Lj_marg.max() + 1e-12)
    ax.plot(hr_grid, l1n, color=colors["post1"], linewidth=2, label="L1: IDMC futility")
    ax.plot(hr_grid, ljn, color=colors["final"], linewidth=2,
            label=f"L_joint: 72 deaths + M{EVIDENCE_MONTH_FLOOR}")
    ax.axvline(HR_THRESHOLD, color=colors["vline"], linestyle="--", linewidth=1.5,
               label=f"HR = {HR_THRESHOLD}")
    ax.set_title("Marginalised Likelihoods (normalised)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Hazard Ratio (HR)", fontsize=10)
    ax.set_ylabel("Relative Likelihood", fontsize=10)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.2)

    # Panel 4: Full evolution
    ax = axes[1, 1]
    ax.plot(hr_grid, hr_prior, color=colors["prior"], linewidth=1.5, linestyle="--",
            label="Prior (mode ≈ 0.80)")
    ax.plot(hr_grid, post1, color=colors["post1"], linewidth=1.5, linestyle=":",
            label="+ IDMC futility pass")
    ax.plot(hr_grid, post_final, color=colors["final"], linewidth=2.5,
            label="+ Joint evidence (FINAL)")
    ax.axvline(HR_THRESHOLD, color=colors["vline"], linestyle="--", linewidth=1.5,
               label=f"HR = {HR_THRESHOLD} (success)")
    ax.fill_between(
        hr_grid[hr_grid <= HR_THRESHOLD],
        post_final[hr_grid <= HR_THRESHOLD],
        alpha=0.3, color=colors["final"],
    )
    ax.set_title("Full Bayesian Evolution", fontsize=11, fontweight="bold")
    ax.set_xlabel("Hazard Ratio (HR)", fontsize=10)
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(True, alpha=0.2)

    ax.text(
        0.03, 0.95,
        f"Posterior median HR: {median_hr:.3f}\n"
        f"90% CI: [{ci_lo:.3f}, {ci_hi:.3f}]\n"
        f"P(HR ≤ {HR_THRESHOLD}): {p_success*100:.1f}%",
        transform=ax.transAxes, fontsize=9, va="top",
        bbox=dict(boxstyle="round,pad=0.4", fc="white", ec=colors["final"], alpha=0.9),
    )

    plt.tight_layout()
    plt.savefig("sls_regal_bayesian_v2.png", dpi=150, bbox_inches="tight")
    print(f"  Plot saved → sls_regal_bayesian_v2.png")
    plt.show()


# ====================================================================
if __name__ == "__main__":
    main()
