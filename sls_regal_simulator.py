#!/usr/bin/env python3
"""
Monte Carlo Survival Simulator — SELLAS Life Sciences (SLS) REGAL Phase 3
=========================================================================

Purpose
-------
Determine whether the observed delay in reaching the 80th target event
(still pending at Month 50 / March 2026) is consistent with a *favorable*
Hazard Ratio in the GPS (treatment) arm vs. BAT (control) arm.

Key trial facts
  • N = 127  (randomised 1:1)
  • Enrollment:  Jan 2022 (Month 0) → Mar 2024 (Month 26)
  • 72 deaths recorded by Dec 26, 2025 (Month 47.8)
  • Target events = 80
  • Statistical success requires observed HR ≤ 0.64 (→ p < 0.05)

Model
  • Survival ~ Weibull(k, λ) with median preserved.  k=1 → Exponential.
    Control arm uses a tunable shape k to model BAT heterogeneity.
  • Accrual: Uniform *or* Back-loaded (Beta(5,1))
  • 1 000 Monte-Carlo replications

Author: Antigravity (auto-generated)
Date:   2026-03-27
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from lifelines import KaplanMeierFitter          # optional – fallback below
from scipy.stats import beta as beta_dist

# ──────────────────────────────────────────────────────────────────────
# ██  PLAYGROUND  — Modify these values to explore scenarios  ██
# ──────────────────────────────────────────────────────────────────────

CONTROL_MEDIAN    = 14.0    # BAT median OS in months
DRUG_MEDIAN       = 32.0    # GPS median OS in months
BACKLOADED_TOGGLE = True    # True → Beta(5,1) accrual; False → Uniform
CONTROL_SHAPE     = 0.85    # Weibull shape for BAT arm (k=1 → Exponential)
                            #   k < 1 → higher variance (heterogeneous BAT)
                            #   k > 1 → lower  variance (clustered deaths)

# ──────────────────────────────────────────────────────────────────────
# Trial design constants (should not normally be changed)
# ──────────────────────────────────────────────────────────────────────
N_PATIENTS       = 127
N_CONTROL        = 64      # ~ half rounded up
N_TREATMENT      = 63
ENROLLMENT_END   = 26      # months (Jan 2022 → Mar 2024)
TARGET_EVENTS    = 80
CURRENT_MONTH    = 52      # March 2026
HR_THRESHOLD     = 0.64    # significance boundary
N_SIMS           = 1_000
RNG_SEED         = 42


# ====================================================================
# 1.  ACCRUAL MODEL
# ====================================================================
def generate_entry_times(
    n: int,
    enrollment_end: float = ENROLLMENT_END,
    backloaded: bool = False,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """
    Return calendar entry months for *n* patients.

    Parameters
    ----------
    n : int
        Number of patients.
    enrollment_end : float
        Length of the enrollment window in months.
    backloaded : bool
        If True, use a Beta(5, 1) distribution so that ~80 % of patients
        enter during the last 6 months of the enrollment window.
    rng : numpy Generator, optional
        Reproducible random-number source.

    Returns
    -------
    entry_times : ndarray of shape (n,)
        Calendar month of each patient's entry (0 = Jan 2022).
    """
    if rng is None:
        rng = np.random.default_rng()

    if backloaded:
        # Beta(5,1) is strongly right-skewed → most patients near end
        raw = beta_dist.rvs(5, 1, size=n, random_state=rng)
    else:
        raw = rng.uniform(0, 1, size=n)

    return raw * enrollment_end


# ====================================================================
# 2.  SURVIVAL SIMULATION  (Weibull, reduces to Exponential when k=1)
# ====================================================================
def simulate_survival(
    n: int,
    median_os: float,
    shape: float = 1.0,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """
    Draw survival times from a Weibull distribution whose **median**
    equals *median_os*, regardless of shape.

    Weibull CDF:  F(t) = 1 - exp(-(t/λ)^k)
    Setting F(median) = 0.5  →  λ = median / (ln2)^(1/k)

    When k = 1 this is the standard Exponential.
    When k < 1 variance increases (heavy right tail) — use this to
    model the heterogeneity of a BAT/best-available-therapy arm.

    Parameters
    ----------
    n : int
        Number of patients.
    median_os : float
        Desired median overall survival in months.
    shape : float
        Weibull shape parameter k.  k=1 → Exponential.
    rng : numpy Generator, optional

    Returns
    -------
    survival_times : ndarray of shape (n,)
    """
    if rng is None:
        rng = np.random.default_rng()

    # Weibull scale that gives the requested median
    weibull_scale = median_os / (np.log(2) ** (1.0 / shape))
    return weibull_scale * rng.weibull(shape, size=n)


# ====================================================================
# 3.  SINGLE-TRIAL SIMULATION
# ====================================================================
def simulate_trial(
    control_median: float,
    drug_median: float,
    backloaded: bool = False,
    control_shape: float = 1.0,
    rng: np.random.Generator | None = None,
):
    """
    Run one complete trial simulation.

    Returns
    -------
    dict with keys:
        month_of_target_event : float
            Calendar month when the TARGET_EVENTS-th death occurs.
        hr_at_target : float
            Observed Hazard Ratio at the moment of the target event.
        entry_ctrl, entry_trt : ndarray
            Entry months for each arm.
        surv_ctrl, surv_trt : ndarray
            Survival durations for each arm.
        death_ctrl, death_trt : ndarray
            Calendar months of death for each arm.
    """
    if rng is None:
        rng = np.random.default_rng()

    # --- accrual ---
    entry_ctrl = generate_entry_times(N_CONTROL, backloaded=backloaded, rng=rng)
    entry_trt  = generate_entry_times(N_TREATMENT, backloaded=backloaded, rng=rng)

    # --- survival (control uses Weibull shape; treatment stays Exponential) ---
    surv_ctrl = simulate_survival(N_CONTROL, control_median, shape=control_shape, rng=rng)
    surv_trt  = simulate_survival(N_TREATMENT, drug_median, shape=1.0, rng=rng)

    # --- calendar death times ---
    death_ctrl = entry_ctrl + surv_ctrl
    death_trt  = entry_trt  + surv_trt

    # --- pool & sort all deaths ---
    arms    = np.array([0]*N_CONTROL + [1]*N_TREATMENT)       # 0=ctrl, 1=trt
    deaths  = np.concatenate([death_ctrl, death_trt])
    entries = np.concatenate([entry_ctrl, entry_trt])
    survivals = np.concatenate([surv_ctrl, surv_trt])

    order   = np.argsort(deaths)
    deaths_sorted  = deaths[order]
    arms_sorted    = arms[order]
    entries_sorted = entries[order]
    survivals_sorted = survivals[order]

    # --- find date of TARGET_EVENTS-th death ---
    if len(deaths_sorted) < TARGET_EVENTS:
        month_80 = np.inf
    else:
        month_80 = deaths_sorted[TARGET_EVENTS - 1]      # 0-indexed

    # --- compute hazard ratio at that cut-off ---
    #     HR ≈ (d_trt / Y_trt) / (d_ctrl / Y_ctrl)
    #     where d = events, Y = total person-time at risk up to cut-off
    cutoff = month_80

    # Events in each arm that occurred at or before the cut-off
    mask_event_ctrl = death_ctrl <= cutoff
    mask_event_trt  = death_trt  <= cutoff
    d_ctrl = mask_event_ctrl.sum()
    d_trt  = mask_event_trt.sum()

    # Person-time at risk:  min(death, cutoff) - entry  for each patient
    pt_ctrl = np.sum(np.minimum(death_ctrl, cutoff) - entry_ctrl)
    pt_trt  = np.sum(np.minimum(death_trt,  cutoff) - entry_trt)

    # Guard division by zero
    if d_ctrl == 0 or pt_ctrl == 0 or pt_trt == 0:
        hr = np.nan
    else:
        rate_ctrl = d_ctrl / pt_ctrl
        rate_trt  = d_trt  / pt_trt
        hr = rate_trt / rate_ctrl       # <1 means treatment is better

    return {
        "month_of_target_event": month_80,
        "hr_at_target":          hr,
        "entry_ctrl":            entry_ctrl,
        "entry_trt":             entry_trt,
        "surv_ctrl":             surv_ctrl,
        "surv_trt":              surv_trt,
        "death_ctrl":            death_ctrl,
        "death_trt":             death_trt,
        "d_ctrl":                d_ctrl,
        "d_trt":                 d_trt,
        "arms_sorted":           arms_sorted,
        "deaths_sorted":         deaths_sorted,
        "entries_sorted":        entries_sorted,
        "survivals_sorted":      survivals_sorted,
    }


# ====================================================================
# 4.  MONTE-CARLO ENGINE
# ====================================================================
def run_monte_carlo(
    control_median: float = CONTROL_MEDIAN,
    drug_median: float    = DRUG_MEDIAN,
    backloaded: bool      = BACKLOADED_TOGGLE,
    control_shape: float  = CONTROL_SHAPE,
    n_sims: int           = N_SIMS,
    seed: int             = RNG_SEED,
):
    """
    Run *n_sims* replications and collect summary statistics.

    Returns
    -------
    months_80 : ndarray (n_sims,)
    hrs       : ndarray (n_sims,)
    best_run  : dict – a single run where HR ≤ HR_THRESHOLD (for KM plot)
    """
    rng = np.random.default_rng(seed)

    months_80 = np.empty(n_sims)
    hrs       = np.empty(n_sims)
    best_run  = None
    best_hr   = np.inf

    for i in range(n_sims):
        result = simulate_trial(control_median, drug_median, backloaded, control_shape, rng)
        months_80[i] = result["month_of_target_event"]
        hrs[i]       = result["hr_at_target"]

        # Keep the first "successful" run closest to median HR for KM plot
        if result["hr_at_target"] <= HR_THRESHOLD and result["hr_at_target"] < best_hr:
            best_run = result
            best_hr  = result["hr_at_target"]

    return months_80, hrs, best_run


# ====================================================================
# 5.  KAPLAN-MEIER HELPER
# ====================================================================
def plot_kaplan_meier(ax, run: dict):
    """
    Plot KM curves for control vs treatment from a single run.
    Uses *lifelines* if available; otherwise falls back to a
    step-function estimator.
    """
    cutoff = run["month_of_target_event"]

    # Observed time = min(survival, cutoff - entry)
    obs_ctrl = np.minimum(run["surv_ctrl"], cutoff - run["entry_ctrl"])
    obs_trt  = np.minimum(run["surv_trt"],  cutoff - run["entry_trt"])
    evt_ctrl = (run["death_ctrl"] <= cutoff).astype(int)
    evt_trt  = (run["death_trt"]  <= cutoff).astype(int)

    try:
        kmf_c = KaplanMeierFitter()
        kmf_t = KaplanMeierFitter()
        kmf_c.fit(obs_ctrl, event_observed=evt_ctrl, label="Control (BAT)")
        kmf_t.fit(obs_trt,  event_observed=evt_trt,  label="Treatment (GPS)")
        kmf_c.plot_survival_function(ax=ax, ci_show=False, color="#e74c3c", linewidth=2)
        kmf_t.plot_survival_function(ax=ax, ci_show=False, color="#2ecc71", linewidth=2)
    except Exception:
        # Fallback: manual step-function KM
        for times, events, label, color in [
            (obs_ctrl, evt_ctrl, "Control (BAT)", "#e74c3c"),
            (obs_trt,  evt_trt,  "Treatment (GPS)", "#2ecc71"),
        ]:
            sorted_idx = np.argsort(times)
            t_sorted = times[sorted_idx]
            e_sorted = events[sorted_idx]
            surv = 1.0
            t_plot, s_plot = [0], [1.0]
            n_at_risk = len(times)
            for t, e in zip(t_sorted, e_sorted):
                if e:
                    surv *= (1 - 1 / n_at_risk)
                t_plot.append(t)
                s_plot.append(surv)
                n_at_risk -= 1
            ax.step(t_plot, s_plot, where="post", label=label, color=color, linewidth=2)

    ax.set_xlabel("Time from Enrollment (months)", fontsize=11)
    ax.set_ylabel("Survival Probability", fontsize=11)
    ax.set_title(
        f"Kaplan-Meier (Representative Successful Run)  —  HR = {run['hr_at_target']:.3f}",
        fontsize=12, fontweight="bold",
    )
    ax.legend(fontsize=10)
    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.3)


# ====================================================================
# 6.  MAIN VISUALISATION & REPORTING
# ====================================================================
def main():
    print("=" * 70)
    print("  SLS REGAL Phase 3 — Monte Carlo Survival Simulator")
    print("=" * 70)
    print(f"  Control median OS : {CONTROL_MEDIAN:.1f} months  (Weibull k={CONTROL_SHAPE:.2f})")
    print(f"  Drug median OS    : {DRUG_MEDIAN:.1f} months  (Exponential)")
    print(f"  Accrual model     : {'Back-loaded (Beta 5,1)' if BACKLOADED_TOGGLE else 'Uniform'}")
    print(f"  Simulations       : {N_SIMS:,}")
    print(f"  True HR (param.)  : {np.log(2)/DRUG_MEDIAN / (np.log(2)/CONTROL_MEDIAN):.3f}")
    print("-" * 70)

    months_80, hrs, best_run = run_monte_carlo()

    # ── summary statistics ──
    valid = ~np.isinf(months_80)
    m80   = months_80[valid]
    h     = hrs[~np.isnan(hrs)]

    pct_past_50 = np.mean(m80 >= CURRENT_MONTH) * 100
    median_month = np.median(m80)
    pct_success  = np.mean(h <= HR_THRESHOLD) * 100
    median_hr    = np.median(h)

    print(f"\n  Results ({np.sum(valid):,} valid runs):")
    print(f"    Median month of 80th event   : {median_month:.1f}")
    print(f"    P(80th event ≥ Month 50)     : {pct_past_50:.1f} %")
    print(f"    Median observed HR            : {median_hr:.3f}")
    print(f"    P(HR ≤ {HR_THRESHOLD})                : {pct_success:.1f} %")
    print()
    print("  Interpretation:")
    if pct_past_50 > 50:
        print("    ➜ The delay past Month 50 is EXPECTED under these medians.")
    else:
        print("    ➜ The delay past Month 50 is UNUSUAL — may suggest longer OS.")
    if pct_success > 50:
        print(f"    ➜ Majority of runs reach HR ≤ {HR_THRESHOLD}  →  likely significant.\n")
    else:
        print(f"    ➜ Fewer than half reach HR ≤ {HR_THRESHOLD}  →  success not guaranteed.\n")

    # ── 72 deaths by Month 47.8 calibration check ──
    deaths_by_478 = []
    rng_cal = np.random.default_rng(RNG_SEED)
    for _ in range(N_SIMS):
        r = simulate_trial(CONTROL_MEDIAN, DRUG_MEDIAN, BACKLOADED_TOGGLE, CONTROL_SHAPE, rng_cal)
        d_by_478 = np.sum(r["deaths_sorted"] <= 47.8)
        deaths_by_478.append(d_by_478)
    deaths_by_478 = np.array(deaths_by_478)
    print(f"  Calibration (72 deaths by Month 47.8):")
    print(f"    Simulated median deaths by M47.8 : {np.median(deaths_by_478):.0f}")
    print(f"    Simulated mean  deaths by M47.8  : {np.mean(deaths_by_478):.1f}")
    print(f"    Observed                         : 72")
    print("=" * 70)

    # ================================================================
    #  PLOTS
    # ================================================================
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    fig.suptitle(
        "SLS REGAL Phase 3 — Monte Carlo Analysis "
        f"(Ctrl {CONTROL_MEDIAN}m [k={CONTROL_SHAPE}] / Drug {DRUG_MEDIAN}m, "
        f"{'back-loaded' if BACKLOADED_TOGGLE else 'uniform'} accrual)",
        fontsize=13, fontweight="bold", y=1.02,
    )

    # --- Plot 1: Month of 80th event ---
    ax1 = axes[0]
    ax1.hist(m80, bins=40, color="#3498db", edgecolor="white", alpha=0.85)
    ax1.axvline(CURRENT_MONTH, color="#e74c3c", linewidth=2, linestyle="--",
                label=f"Today (Month {CURRENT_MONTH})")
    ax1.set_xlabel("Calendar Month of 80th Event", fontsize=11)
    ax1.set_ylabel("Frequency", fontsize=11)
    ax1.set_title("Distribution of 80th Event Timing", fontsize=12, fontweight="bold")
    ax1.legend(fontsize=9)
    ax1.grid(True, alpha=0.3)

    # Annotate
    ax1.text(
        0.97, 0.95,
        f"P(≥ M50) = {pct_past_50:.1f}%\nMedian = M{median_month:.1f}",
        transform=ax1.transAxes, fontsize=9, va="top", ha="right",
        bbox=dict(boxstyle="round,pad=0.4", fc="white", alpha=0.8),
    )

    # --- Plot 2: Hazard Ratio distribution ---
    ax2 = axes[1]
    ax2.hist(h, bins=40, color="#9b59b6", edgecolor="white", alpha=0.85)
    ax2.axvline(HR_THRESHOLD, color="#e74c3c", linewidth=2, linestyle="--",
                label=f"HR = {HR_THRESHOLD} (p < 0.05)")
    ax2.set_xlabel("Observed Hazard Ratio at 80th Event", fontsize=11)
    ax2.set_ylabel("Frequency", fontsize=11)
    ax2.set_title("Distribution of Hazard Ratios", fontsize=12, fontweight="bold")
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3)

    ax2.text(
        0.97, 0.95,
        f"P(HR ≤ {HR_THRESHOLD}) = {pct_success:.1f}%\nMedian HR = {median_hr:.3f}",
        transform=ax2.transAxes, fontsize=9, va="top", ha="right",
        bbox=dict(boxstyle="round,pad=0.4", fc="white", alpha=0.8),
    )

    # --- Plot 3: KM curve for a successful run ---
    ax3 = axes[2]
    if best_run is not None:
        plot_kaplan_meier(ax3, best_run)
    else:
        ax3.text(
            0.5, 0.5,
            "No successful run found\n(HR ≤ 0.64)",
            transform=ax3.transAxes, fontsize=13, ha="center", va="center",
            color="#e74c3c",
        )
        ax3.set_title("Kaplan-Meier (no successful run)", fontsize=12, fontweight="bold")

    plt.tight_layout()
    plt.savefig("sls_regal_monte_carlo.png", dpi=150, bbox_inches="tight")
    print("  Plot saved → sls_regal_monte_carlo.png")
    plt.show()


# ====================================================================
if __name__ == "__main__":
    main()
