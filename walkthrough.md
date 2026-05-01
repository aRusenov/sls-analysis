# SLS REGAL Phase 3 — Bayesian Hazard Ratio Estimation from Public Data

## Technical Walkthrough for Peer Review

**Date:** April 28, 2026
**Source files:** `sls_regal_simulator.py` (Monte Carlo engine), `sls_regal_bayesian.py` (Bayesian updater)
**Dependencies:** `numpy`, `scipy`, `matplotlib`, `lifelines`

---

## A. Study Design

### A.1 Trial Overview

The REGAL trial (NCT05026073) is a Phase 3, randomised, open-label study evaluating **galinpepimut-S (GPS)** vs. **Best Available Therapy (BAT)** as maintenance in adult patients with Acute Myeloid Leukaemia (AML) in remission.

| Parameter | Value |
|---|---|
| Sponsor | SELLAS Life Sciences (SLS) |
| Drug | Galinpepimut-S (GPS), a WT1-targeting immunotherapy |
| Indication | AML maintenance in first or second complete remission |
| Randomisation | 1:1 (GPS vs. BAT) |
| Total enrolled | N = 127 |
| Control arm (BAT) | n = 64 |
| Treatment arm (GPS) | n = 63 |
| Primary endpoint | Overall Survival (OS) |
| Statistical test | Log-rank test (one-sided α = 0.025, two-sided α = 0.05) |
| Target events | 80 deaths (pre-specified for final analysis) |
| Success threshold | Observed HR ≤ 0.64 (corresponds to p < 0.05) |
| Enrollment window | January 2022 (Month 0) → March 2024 (Month 26) |

### A.2 Trial Timeline

```
Month 0 ──────── Month 26 ────── Month 47.8 ──── Month 52
Jan 2022         Mar 2024         Dec 2025         Apr 2026
│                │                │                │
├─ Enrollment ──►│                │                │
│  starts        │ Enrollment     │ 72 deaths      │ 80th event
│                │ closes         │ reported       │ still not
│                │                │                │ reached
│                │    Month ~44   │                │
│                │    Jan 2025    │                │
│                │    IDMC passes │                │
│                │    futility at │                │
│                │    60 events   │                │
```

---

## B. Publicly Known Parameters (Evidence Base)

All evidence used in this analysis is derived from public filings (SEC 10-K/10-Q), press releases, and ClinicalTrials.gov. No non-public or insider information is used.

### B.1 Hard Data Points

| # | Evidence | Source | Date |
|---|---|---|---|
| 1 | **IDMC passed pre-specified futility analysis** at ~60 events. The trial was not stopped for futility. | SLS press release | Jan 2025 |
| 2 | **72 deaths recorded** by the data cutoff date. | SEC filing (10-K) | Dec 26, 2025 (Month 47.8) |
| 3 | **80th event has not yet occurred.** No final analysis readout has been announced. | Absence of press release / SEC filing | As of Apr 2026 (Month 52) |

### B.2 What We Do NOT Know

> [!IMPORTANT]
> The following critical parameters are **not** publicly disclosed and must be estimated or marginalised over:

- **True median OS of either arm** — we only observe aggregate event counts, not arm-level data
- **Exact futility boundary** — the IDMC's stopping rule (e.g., O'Brien-Fleming boundary) is not public; we approximate it as HR < 0.90
- **Accrual pattern** — whether enrollment was uniform or back-loaded across the 26-month window
- **Dropout / censoring rates** — assumed zero in this model
- **Individual patient data** — only aggregate counts are available

### B.3 Literature-Derived Parameters

| Parameter | Value Used | Rationale |
|---|---|---|
| BAT median OS (AML maintenance) | ~8–12 months | Published literature on second-line/maintenance AML. SOTA BAT ≈ 8 months; 12–14 months is a conservative (generous to control) upper bound. |
| Weibull shape for BAT arm (k) | 0.85 | k < 1 models heterogeneity typical of BAT cohorts where a subset of patients have unexpectedly long survival. This is a modelling assumption. |
| Treatment arm survival shape | k = 1.0 (Exponential) | Standard assumption for a novel immunotherapy with no prior shape data. |

---

## C. Code Documentation

### C.1 Architecture

The analysis consists of two scripts:

```mermaid
graph LR
    A["sls_regal_simulator.py"] -->|"provides: generate_entry_times,<br>simulate_survival,<br>trial constants"| B["sls_regal_bayesian.py"]
    B -->|"outputs"| C["Posterior P(HR | evidence)"]
    B -->|"saves"| D["sls_regal_bayesian_v2.png"]
```

- **`sls_regal_simulator.py`** — A standalone Monte Carlo simulator for exploring specific (CONTROL_MEDIAN, DRUG_MEDIAN) scenarios. Provides reusable functions for accrual and survival simulation.
- **`sls_regal_bayesian.py`** — The Bayesian inference engine. Sweeps over a 2D grid of (HR, control_median), estimates likelihoods via Monte Carlo, and produces a posterior distribution over HR.

---

### C.2 Generative Model (per simulated trial)

Each Monte Carlo trial follows this generative process:

```mermaid
graph TD
    subgraph "For each patient i in arm a"
        A["Draw entry time<br>t_entry ~ Accrual(model)"] --> B["Draw survival time<br>t_surv ~ Weibull(k_a, λ_a)"]
        B --> C["Calendar death time<br>t_death = t_entry + t_surv"]
    end
    C --> D["Pool all 127 deaths<br>Sort chronologically"]
    D --> E["Extract summary statistics:<br>• deaths by M47.8<br>• month of 80th event<br>• person-time HR at event 60"]
```

#### C.2.1 Accrual Model

Two accrual models are supported:

| Model | Distribution | Behaviour |
|---|---|---|
| Uniform | U(0, 26) | Patients enter evenly across the 26-month enrollment window |
| Back-loaded | Beta(5, 1) × 26 | ~80% of patients enter in the last third of the window |

**Rationale:** Clinical trials often experience slow initial enrollment that accelerates as more sites open. Beta(5,1) is a simple parametric model for this phenomenon. In the Bayesian script, accrual uncertainty is incorporated by randomly choosing uniform vs. back-loaded with 50/50 probability for each simulated trial.

#### C.2.2 Survival Model

Survival times are drawn from a Weibull distribution parameterised by its **median**:

$$F(t) = 1 - \exp\left(-\left(\frac{t}{\lambda}\right)^k\right)$$

Setting $F(\text{median}) = 0.5$ gives: $\lambda = \frac{\text{median}}{(\ln 2)^{1/k}}$

| Arm | Shape (k) | Rationale |
|---|---|---|
| Control (BAT) | 0.85 | k < 1 produces a heavy right tail (high variance), modelling the heterogeneity of BAT cohorts where some patients respond unusually well to salvage therapies |
| Treatment (GPS) | 1.0 | Exponential (memoryless). Standard assumption when no prior shape information is available for a novel agent |

**Rationale for Weibull over Exponential for control:** The pure Exponential (k=1) has a constant hazard rate, which is unrealistic for AML where early deaths are common but a subset of patients can survive much longer. The Weibull with k=0.85 captures this heterogeneity while preserving the specified median.

#### C.2.3 Hazard Ratio Computation

At the 60th event (for the futility likelihood), the HR is computed using **person-time at risk**, not a crude event ratio:

$$\text{HR} = \frac{d_{\text{trt}} / Y_{\text{trt}}}{d_{\text{ctrl}} / Y_{\text{ctrl}}}$$

where:
- $d_a$ = number of deaths in arm $a$ up to the cutoff
- $Y_a$ = total person-months at risk in arm $a$ = $\sum_i \min(t_{\text{death},i},\ t_{\text{cutoff}}) - t_{\text{entry},i}$

This is the standard incidence rate ratio estimator, which correctly accounts for differential follow-up time between arms.

---

### C.3 Bayesian Framework

#### C.3.1 Parameter of Interest

The primary parameter is the **true Hazard Ratio** (HR = hazard_treatment / hazard_control). HR < 1 means the drug extends survival.

#### C.3.2 Prior Distributions

Two priors are specified:

**HR Prior**

$$\text{HR} \sim \text{LogNormal}(\mu, \sigma)$$

with $\sigma = 0.35$ and $\mu = \ln(0.80) + \sigma^2$, giving a **mode ≈ 0.80**.

| Property | Value |
|---|---|
| Mode | 0.80 |
| Median | 0.82 |
| 90% interval | [0.48, 1.15] |
| P(HR ≤ 0.64) under prior | 19.5% |

**Rationale:** This is a *sceptical* prior that centres belief around "the drug probably helps a little (HR ~ 0.80), but we aren't sure." It assigns ~20% prior probability to trial success (HR ≤ 0.64), reflecting genuine pre-data uncertainty. The LogNormal is a natural choice for a ratio parameter that must be positive.

> [!NOTE]
> A less sceptical prior (e.g., mode at 0.60) would produce a higher posterior P(success). A more sceptical prior (mode at 1.0, i.e., no effect) would produce a lower posterior. The reviewer should assess whether mode = 0.80 is appropriately neutral.

**Control Median OS Prior**

$$m_{\text{ctrl}} \sim \mathcal{N}(9.0,\ 2.0)$$

truncated to the grid [5, 15] months.

**Rationale:** State-of-the-art BAT median OS in AML maintenance is approximately 8 months. Published analyses treating 12–14 months as a control median describe this as a *conservative* (generous to control) assumption. The prior is centred at 9 months with σ = 2, assigning most weight to the 5–13 month range and negligible weight beyond 15 months, which would be clinically unprecedented for this population.

#### C.3.3 Likelihood Estimation

Likelihoods are estimated via **simulation-based inference** (Approximate Bayesian Computation flavour). For each candidate (HR, control_median) pair:

1. Derive `drug_median = control_median / HR`
2. Run 1,000 Monte Carlo trials
3. Compute two likelihoods:

**L1: IDMC Futility Pass**

$$L_1(\text{HR}, m_{\text{ctrl}}) = \frac{1}{N} \sum_{s=1}^{N} \mathbf{1}\left[\text{HR}_{\text{person-time}}^{(s)} \text{ at event 60} < 0.90\right]$$

This is the fraction of simulated trials where the person-time-based HR at the 60th event is below the approximate futility cutoff.

> [!WARNING]
> The true IDMC futility boundary is not publicly known. We approximate it as HR < 0.90. If the actual boundary was more permissive (e.g., HR < 1.10), L1 would be flatter and less informative, which would widen the posterior.

**L_joint: Death Count AND Event Delay (joint)**

$$L_{\text{joint}}(\text{HR}, m_{\text{ctrl}}) = \frac{1}{N} \sum_{s=1}^{N} \left[\exp\left(-\frac{(d_{47.8}^{(s)} - 72)^2}{2 \cdot 2.5^2}\right) \cdot \mathbf{1}\left[m_{80}^{(s)} \geq 52\right]\right]$$

This combines two pieces of evidence as a **single joint likelihood**:

- **Death count match:** A Gaussian kernel centred at 72 deaths with bandwidth σ = 2.5, applied to the simulated death count at Month 47.8.
- **Event delay:** A binary indicator that the 80th event has not occurred by Month 52.

> [!IMPORTANT]
> **Why joint, not separate?** The death count by M47.8 and the month of the 80th event are observations from the *same* cumulative death process. They are strongly positively correlated. Treating these as independent likelihoods and multiplying them double-counts the information, artificially narrowing the posterior. The joint likelihood correctly captures their correlation.

#### C.3.4 Marginalisation Over Control Median

The 2D likelihood $L(\text{HR}, m_{\text{ctrl}})$ is marginalised over the control median:

$$L(\text{HR}) = \int L(\text{HR}, m_{\text{ctrl}}) \cdot \pi(m_{\text{ctrl}}) \, dm_{\text{ctrl}}$$

computed via trapezoidal integration over the 10-point grid.

**Rationale:** Fixing the control median to a single value is equivalent to asserting that value is known with certainty. Since we do *not* know the true BAT median, marginalisation properly propagates this uncertainty into the posterior over HR.

#### C.3.5 Bayesian Update

The posterior is computed sequentially:

$$\pi_1(\text{HR}) \propto \pi_0(\text{HR}) \cdot L_1(\text{HR})$$
$$\pi_{\text{final}}(\text{HR}) \propto \pi_1(\text{HR}) \cdot L_{\text{joint}}(\text{HR})$$

Each update multiplies the current distribution by the likelihood and renormalises via trapezoidal integration.

#### C.3.6 Computational Details

| Parameter | Value | Rationale |
|---|---|---|
| HR grid | [0.10, 1.20], 100 points | Extends to 0.10 to avoid truncation of posterior mass |
| Control median grid | [5.0, 15.0], 10 points | Covers the clinically plausible range |
| MC sims per grid point | 1,000 | Balances likelihood smoothness vs. runtime |
| Total simulations | 1,000,000 | |
| RNG seed | 2026 | For reproducibility |

---

## D. Results and Interpretation

### D.1 Output Summary

```
  HR PRIOR (LogNormal, mode ≈ 0.80)
    Posterior median HR          : 0.820
    90% credible interval        : [0.484,  1.145]
    P(HR ≤ 0.64)                : 19.5 %

  After Evidence 1: IDMC futility pass (60 events)
    Posterior median HR          : 0.724
    Posterior mean  HR           : 0.740
    90% credible interval        : [0.449,  1.064]
    P(HR ≤ 0.64)                : 30.2 %

  After Evidence 2 (joint): 72 deaths by M47.8 + 80th event ≥ M52
    Posterior median HR          : 0.437
    Posterior mean  HR           : 0.452
    90% credible interval        : [0.284,  0.641]
    P(HR ≤ 0.64)                : 93.9 %
```

### D.2 Interpretation

#### Prior → After Evidence 1 (IDMC futility pass)

The IDMC's decision not to stop for futility at 60 events is a relatively **weak** signal. It shifts the median HR from 0.82 → 0.72 and raises P(success) from 19.5% → 30.2%. This is expected: passing a futility boundary only rules out clearly ineffective scenarios.

#### After Evidence 1 → After Evidence 2 (joint: death count + delay)

The combined observation of 72 deaths by M47.8 and the 80th event not occurring by M52 is the **dominant signal**. It shifts the median HR from 0.72 → 0.44 and raises P(success) from 30.2% → 93.9%.

**Why is this so informative?** With a BAT median of ~9 months, most control patients entered in months 10–26 would have died by month 47.8. For only 72 of 127 patients to have died means a substantial fraction of the treatment arm is still alive. Furthermore, the 8 additional deaths needed to reach 80 have not occurred in the 4+ months since the last data point, implying the remaining patients are long-term survivors — a pattern much more consistent with HR ≈ 0.4 than HR ≈ 0.8.

#### Final Posterior

| Metric | Value |
|---|---|
| **Posterior median HR** | 0.437 |
| **Posterior mean HR** | 0.452 |
| **90% credible interval** | [0.284, 0.641] |
| **P(HR ≤ 0.64)** | **93.9%** |

The upper bound of the 90% credible interval (0.641) just barely touches the success threshold of 0.64. This means there is approximately a **5% chance** that the true HR sits above 0.64, in which case the trial would fail to reach statistical significance.

### D.3 Sensitivity Analysis (effect of prior choices)

| Variant | Control Prior | Evidence Treatment | P(HR ≤ 0.64) |
|---|---|---|---|
| v1 (flawed) | Fixed at 14.0m | Independent L2, L3 | 99.8% |
| v1 (flawed) | Fixed at 12.0m | Independent L2, L3 | 99.8% |
| v2 (corrected) | N(13, 3) over [8, 20] | Joint | 63.7% |
| **v2 (corrected, clinical prior)** | **N(9, 2) over [5, 15]** | **Joint** | **93.9%** |

The result is sensitive to the control median prior.

### D.4 Known Limitations

> [!CAUTION]
> This analysis has the following limitations that could materially affect the conclusions:

1. **No dropout or crossover modelling.**
2. **Proportional hazards assumed.**
3. **Futility boundary is approximate.**
4. **Operational delays not modelled.**
5. **Weibull shape for BAT arm is assumed.**
6. **Information loss from aggregate data.**
7. **Statistical success ≠ clinical/regulatory success.**

---

## E. Reproducibility

To reproduce the analysis:

```bash
# Ensure dependencies are installed
pip install numpy scipy matplotlib lifelines

# Run the Bayesian analysis (~7 minutes)
python sls_regal_bayesian.py

# Run the Monte Carlo simulator (exploratory, <10 seconds)
python sls_regal_simulator.py
```

The RNG seed is fixed (`RNG_SEED = 2026` in `sls_regal_bayesian.py`) for reproducibility.
