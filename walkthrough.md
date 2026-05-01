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

# Run the original (v2) Bayesian analysis (~7 minutes)
python sls_regal_bayesian.py

# Run the methodology-corrected (v3) analysis (~30 seconds, vectorised)
python sls_regal_bayesian_v3.py

# Run the Monte Carlo simulator (exploratory, <10 seconds)
python sls_regal_simulator.py
```

The RNG seed is fixed (`RNG_SEED = 2026`) for reproducibility.

---

## F. v3 — Methodology Corrections

A peer review of v2 identified several modelling choices that systematically
biased the posterior toward optimism. `sls_regal_bayesian_v3.py` addresses
them. The headline shifts from **P(HR ≤ 0.64) = 93.9%** (v2) to **42.4%**
(v3) — a fundamentally different conclusion from the same public evidence.

### F.1 What changed and why

| # | Issue in v2 | Fix in v3 | Impact direction |
|---|---|---|---|
| 1 | **Zero censoring.** Every patient assumed observed to death. Open-label, ~4-year, multi-country trial would realistically have 15–25% censoring (consent withdrawal, lost-to-follow-up, administrative). All "missing" deaths attributed to drug effect. | Independent exponential censoring time per patient, median 60 months. ~17% censoring at ctrl median 12 mo. | Reduces optimism |
| 2 | **Control-median prior too low/tight.** `N(9, 2)` over `[5, 15]` ignores QUAZAR-AML-001 (NEJM 2020), which had placebo median OS = 14.8 mo in the same broad population. | `N(12, 3)` over `[6, 20]` — centred ~2-3 mo below QUAZAR to allow for REGAL's CR2 inclusion. | Reduces optimism (largest single lever) |
| 3 | **Hard floor `m80 ≥ 52`.** The actual evidence is "no public announcement by Month 52," not "event 80 has not occurred by Month 52." Industry pipeline from data lock → DSMB review → sponsor PR is 1–3 months. | Explicit operational-delay model: announcement = m80 + lag, lag ~ Normal(2.5, 1.5) months. Likelihood is `1 − Φ((52 − m80 − μ)/σ)`. | Reduces optimism (modest) |
| 4 | **Hard futility cutoff `hr60 < 0.90`.** Real IDMCs use conditional power, not a fixed HR threshold. The exact rule is unknown; v2 picked one specific guess. | Logistic in observed HR: `P(pass) = σ((1.00 − hr60)/0.15)`. Equals 0.5 at HR = 1.00, 0.88 at 0.7, 0.12 at 1.3. | Reduces optimism |
| 5 | **L1 × L_joint multiplied as independent.** Both likelihoods derive from the same simulated death curve through event 60 — multiplying double-counts that information. v2 noted the analogous issue *within* L_joint and bundled deaths+delay; the same fix wasn't applied across L1 and L_joint. | Single joint likelihood `L_all = E_sim[ p_idmc(hr60) · p_dc(d478) · p_no_announce(m80) ]`. The product is taken *inside* the expectation, so per-trial correlations between (hr60, d478, m80) are preserved automatically. | Removes double-counting |
| 6 | **Death-count kernel σ = 2.5** is narrower than the sampling SD of the count statistic. | `σ = 5` (≈ sampling SD around the observed 72 deaths). | Slightly less peaky |
| 7 | **1,000 MC sims/grid point.** Effective sample size at the posterior mode (HR ≈ 0.4) was small. | **3,000 sims/grid point**, fully vectorised across trials (~30 s wall time vs. ~7 min). | More stable estimate |

### F.2 v3 Output

```
  HR PRIOR (LogNormal, mode ≈ 0.80)
    Posterior median HR    : 0.820
    90% credible interval  : [0.484, 1.145]
    P(HR ≤ 0.64)          : 19.5 %

  After joint evidence (IDMC pass + 72 deaths + no-announce-by-M52)
    Posterior median HR    : 0.661
    Posterior mean   HR    : 0.681
    90% credible interval  : [0.417, 0.991]
    P(HR ≤ 0.64)          : 42.4 %
```

Note that the upper bound of the 90% credible interval (0.991) is now *well
above* the success threshold of 0.64 — the data does *not* rule out the
null hypothesis with the level of confidence v2 suggested.

### F.3 Attribution of the shift (single-fix sensitivity)

Each row holds all v3 fixes constant except the one being tested:

| Variant | P(HR ≤ 0.64) | Δ vs v3 |
|---|---|---|
| **v3 (full corrections)** | **42.4%** | — |
| v3 + hard `m80 ≥ 52` floor (no announce delay) | 45.3% | +2.9 pp |
| v3 with no censoring | 60.5% | +18.1 pp |
| v3 with v2's narrow control prior `N(9, 2)` over `[5, 15]` | 69.2% | +26.8 pp |
| v3 + pessimistic prior `N(13, 3.5)`, 25% censoring | 31.0% | −11.4 pp |

Two clear takeaways:

- **The control-median prior is the dominant lever.** The walkthrough's own
  Section D.3 sensitivity table already showed this — moving the prior from
  fixed-14m to `N(13, 3)` collapsed P(success) from 99.8% → 63.7%. v3 makes
  the same point with a different prior choice and other corrections layered
  on. A reasonable analyst can pick a prior that pushes the answer anywhere
  in the **30–70%** range; **94% is not robust to any prior the published
  literature actually supports**.

- **Censoring matters almost as much as the prior.** With realistic dropout,
  ~10–15 of the 127 patients are expected to be censored before any death
  is observed. v2 had nowhere to attribute the resulting "missing" deaths
  except to drug efficacy.

### F.4 Limitations *still* not addressed in v3

These would each, on inspection, further temper the posterior:

1. **Non-proportional hazards in the treatment arm.** Immunotherapies often
   exhibit late-divergence or early-harm patterns; v3 still uses Exponential
   (k = 1) for GPS.
2. **Crossover.** The trial is open-label. BAT patients can pursue other
   active maintenance therapies post-randomisation, which inflates observed
   BAT survival relative to a true "no-treatment" control.
3. **Site-level dropout heterogeneity.** Geopolitical/COVID disruption
   across the 26-month enrollment window likely produced clusters of
   higher censoring at particular sites — not captured by an i.i.d.
   exponential censoring time.
4. **CR1 vs CR2 stratification.** REGAL pools both; CR2 patients carry
   meaningfully worse prognosis. The control-median prior is a single
   number across both subgroups.

### F.5 Caveats: verification of trial constants

The v2 walkthrough Section A states the trial NCT as `NCT05026073` with
enrollment "January 2022 (Month 0) → March 2024 (Month 26)" and population
"first or second complete remission". A direct check against
`ClinicalTrials.gov` reveals **two factual errors** that materially affect
v2 and v3:

| Field | v2 walkthrough says | Actual (ClinicalTrials.gov) |
|---|---|---|
| NCT ID | NCT05026073 *(unrelated trial)* | **NCT04229979** |
| Trial start | January 2022 | **February 8, 2021** (ACTUAL) |
| Population | "CR1 or CR2" | **CR2 / CRp2 only** |

The 13-month calendar offset is large: the 72-deaths data cutoff (Dec 2025)
is **Month 58** from Feb 2021, not Month 47.8. "Today" (Apr 2026) is
**Month 62**, not Month 52. Patients have ~10–14 months *more* follow-up
than v3 modelled, which makes 72 deaths a *stronger* drug-effect signal,
not weaker. The CR2/CRp2 population also has worse baseline prognosis
than v3's prior implicitly assumed.

`sls_regal_bayesian_v4.py` corrects both. See Section G.

---

## G. v4 — Calendar Correction, CR2/CRp2 BAT, and Cure-Mixture Model

The v3 analysis answered a methodologically narrower question — "given v2's
modelling choices, are the priors and likelihoods properly specified?" v4
addresses two further problems:

1. **The trial constants v2/v3 used are wrong.** Calendar and population
   corrections (above) reverse the direction of v3's bearish read.
2. **The GPS-arm survival model.** Weibull k = 1 (exponential, constant
   hazard) is mechanistically inappropriate for an immunotherapy with a
   long-survivor plateau. v4 replaces it with a cure-mixture
   `S(t) = π + (1 − π)·exp(−λt)`, marginalised over the cure fraction π.

### G.1 What v4 changes

| Change | v3 | v4 |
|---|---|---|
| Trial start (Month 0) | Jan 2022 *(wrong)* | **Feb 2021** (per CT.gov) |
| 72-death cutoff | M47.8 | **M58** |
| "Today" | M52 | **M62** |
| BAT prior | N(12, 3) over [6, 20] *(CR1-anchored)* | **N(10, 3) over [5, 18]** *(CR2/CRp2-appropriate)* |
| GPS arm survival | Exponential, median ctrl/HR | **Cure mixture**: π + (1 − π)·Exp(med = m_residual) |
| Inferential target | true HR (well-defined under PH) | **observed HR at event 80** (well-defined under non-PH) |
| M46-events evidence | not used | **Gaussian on m_60_sim − 46, σ = 3** |
| Parameter grid | 2-D (HR × ctrl mOS) | **3-D (BAT × π × residual)** |

### G.2 Output

```
  Marginal posteriors
    BAT mOS                 : median 10.2 mo   90% CI [6.4, 14.4] mo
    GPS cure fraction π     : median 0.26     90% CI [0.0, 0.48]
    GPS residual mOS        : median 28.5 mo  90% CI [12.4, 38.9] mo

  P(observed HR at event 80 ≤ 0.64)  :  97.3 %
```

### G.3 Why this flips v3's conclusion

The 72-deaths data point lives in two very different regimes depending on
the assumed calendar:

- **v3 (M47.8 cutoff, BAT prior centered 12 mo):** patients have averaged
  ~30–40 months follow-up; expected deaths under no drug effect with
  censoring is ~80–90; observed 72 is a moderate signal that admits many
  explanations.
- **v4 (M58 cutoff, BAT prior centered 10 mo):** patients have averaged
  ~40–50 months follow-up; expected deaths under no drug effect *with*
  17% censoring is ~110+; observed 72 is a *strong* signal that requires
  one of: (a) substantial GPS efficacy, (b) much higher BAT mOS than
  CR2/CRp2 literature supports, or (c) much higher censoring than typical.

### G.4 Sensitivity

Each row varies one assumption while holding the rest at v4 defaults:

| Variant | P(success) |
|---|---|
| **v4 default** | **97.3%** |
| Restrict π = 0 only (no cure plateau) | 91.2% |
| π ∈ [0, 0.1] (small cure) | 93.2% |
| π ∈ [0.3, 0.5] (Reddit-style) | 98.9% |
| **Censoring rate** |  |
| Median 60 mo (~17% rate, default) | 97.3% |
| Median 36 mo (~25% rate) | 94.1% |
| Median 24 mo (~40% rate) | 82.1% |
| Median 18 mo (~50% rate) | 60.0% |
| **BAT prior** |  |
| N(8, 2) bearish  | 99.6% |
| N(10, 3) default | 97.3% |
| N(12, 3) HMA+ven heavy | 95.1% |
| N(14, 3) QUAZAR-CR1-like (generous) | 92.0% |
| N(16, 3) most generous | 88.5% |

**Robust finding:** P(success) is consistently 85–99% across reasonable
combinations of cure-fraction prior and BAT prior. The only assumption
that materially knocks it down is **very high censoring (≥ 40%)** — which
would be unusually severe but not implausible for a small-cap, open-label,
multi-country trial running across COVID + Russia/Ukraine disruption.

### G.5 Engagement with the Reddit cure-fraction thesis

The retail-DD post that prompted v4 (`r/sellaslifesciences`, "Why I now
believe cure-fraction is around 50%") has both useful and unreliable
components:

**Worth incorporating (and v4 does):**
- Calendar (Feb 2021 trial start) — verifiable on ClinicalTrials.gov
- Cure-mixture model for GPS survival (mechanistically appropriate)
- The M46-events / M58-deaths slope as evidence (not just one data point)

**Not worth incorporating:**
- Specific point estimate "cure fraction ≈ 50%". Two data points cannot
  pin a 4-parameter cure model; the author finesses this by sweeping
  BAT mOS, which just relocates the indeterminacy.
- HLA → cure-rate proportionality. Source studies are n = 5–9; the
  inferred ratio r ranges 4× (0.128 → 0.512) within the same biological
  story.
- Reported HR ≈ 0.33. Under a cure mixture, "the HR" is time-varying;
  no single number is meaningful.
- Q3 2026 timing for event 80 — heuristic, not probabilistic.

The author's directional conclusion (data favors strong drug effect)
*is* supported by v4, but for a different reason: it's the calendar
correction (the trial has 10+ more months of follow-up than v3 modelled)
that does most of the work, not the cure-mixture model per se.

### G.6 Bottom line across versions

| Version | P(HR ≤ 0.64) | Driver |
|---|---|---|
| v2 | 93.9% | Aggressive priors + double-counting |
| v3 | 42.4% | Tighter priors + censoring + soft likelihoods, **wrong calendar** |
| **v4** | **97.3%** | **Correct calendar + correct population**, cure mixture, single joint likelihood |

The v3 → v4 reversal is dominated by **two factual corrections to the
trial constants** (start date and population), each verifiable in
ClinicalTrials.gov. The cure-mixture refinement adds robustness but is
not the main driver. The data really is bullish — 72 deaths in 127
CR2/CRp2 patients with 4–5 years of follow-up is a strong signal —
provided one accepts the standard assumption that censoring is ~15–25%.
The honest range is **~85–95% P(success)** across reasonable choices,
falling to 60–75% only under extreme (≥ 40%) censoring scenarios.
