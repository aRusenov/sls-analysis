# SLS REGAL Phase 3 Analysis

This project provides a Bayesian framework for estimating the true Hazard Ratio (HR) of the SELLAS Life Sciences (SLS) REGAL Phase 3 clinical trial based on publicly available data points.

## Project Structure

- `sls_regal_simulator.py`: Monte Carlo engine for simulating trial scenarios.
- `sls_regal_bayesian.py`: Bayesian inference engine v2 (the original analysis).
- `sls_regal_bayesian_v3.py`: **Methodology-corrected** Bayesian engine
  (vs v2). Adds administrative censoring, a wider control-median prior,
  soft likelihoods, and a single joint likelihood. Inherits the v2
  walkthrough's incorrect trial-constants — see v4.
- `sls_regal_bayesian_v4.py`: **Trial-constants-corrected** Bayesian
  engine. Uses verified Feb 2021 trial start and CR2/CRp2-only population
  (per ClinicalTrials.gov NCT04229979), replaces the GPS-arm exponential
  with a cure-fraction mixture model, marginalises over (BAT mOS, cure
  fraction π, GPS residual mOS), and reports `P(observed HR at event 80
  ≤ 0.64)` directly rather than a proxy on "true HR" (which is ill-defined
  under non-PH cure models).
- `walkthrough.md`: Study design, methodology, results. Section F
  documents v3 vs v2; Section G documents v4 vs v3 and engages with the
  Reddit cure-mixture thesis.

## Getting Started

1. Install dependencies:
   ```bash
   pip install numpy scipy matplotlib lifelines
   ```
2. Run the original (v2) analysis:
   ```bash
   python sls_regal_bayesian.py
   ```
3. Run the methodology-corrected (v3) analysis:
   ```bash
   python sls_regal_bayesian_v3.py
   ```
4. Run the trial-constants-corrected (v4) analysis:
   ```bash
   python sls_regal_bayesian_v4.py
   ```

| Version | P(success) | Notes |
|---|---|---|
| v2 | 93.9% | Aggressive priors + double-counted likelihoods |
| v3 | 42.4% | Tighter priors + censoring + soft likelihoods. **Uses wrong calendar** (Jan 2022 start) and **wrong population** (CR1+CR2). |
| **v4** | **97.3%** | **Correct calendar (Feb 2021)** + **CR2/CRp2-only BAT prior** + cure-mixture GPS arm + single joint likelihood |

> [!IMPORTANT]
> v3 inherits two factual errors from the v2 walkthrough that turn out to
> dominate its conclusion: the trial started **Feb 8, 2021** (not Jan 2022)
> and enrolls **CR2/CRp2 only** (not CR1 + CR2). Both verified against
> [ClinicalTrials.gov NCT04229979](https://clinicaltrials.gov/study/NCT04229979).
> v4 corrects them. The 13-month calendar offset means patients have ~10
> months *more* follow-up at every public datapoint than v3 modelled,
> which makes 72 observed deaths a much stronger drug-effect signal.

For a full technical deep-dive, see [walkthrough.md](walkthrough.md).
The v4 corrections and Reddit-style cure-mixture engagement are documented
in **Section G**.
