# SLS REGAL Phase 3 Analysis

This project provides a Bayesian framework for estimating the true Hazard Ratio (HR) of the SELLAS Life Sciences (SLS) REGAL Phase 3 clinical trial based on publicly available data points.

## Project Structure

- `sls_regal_simulator.py`: Monte Carlo engine for simulating trial scenarios.
- `sls_regal_bayesian.py`: Bayesian inference engine v2 (the original analysis).
- `sls_regal_bayesian_v3.py`: **Methodology-corrected** Bayesian engine. Adds
  administrative censoring, a wider/less-informative control-median prior,
  soft (rather than hard) likelihoods for the IDMC futility pass and the
  "no announcement by Month 52" event, and a single joint likelihood over
  all three pieces of evidence to avoid double-counting the shared death
  process.
- `walkthrough.md`: Study design, statistical methodology, results, and
  Section F documents the v3 corrections and the impact on the posterior.

## Getting Started

1. Install dependencies:
   ```bash
   pip install numpy scipy matplotlib lifelines
   ```
2. Run the original (v2) analysis:
   ```bash
   python sls_regal_bayesian.py
   ```
3. Run the corrected (v3) analysis:
   ```bash
   python sls_regal_bayesian_v3.py
   ```

| Version | P(HR ≤ 0.64) | Posterior median HR | 90% credible interval |
|---|---|---|---|
| v2 | 93.9% | 0.437 | [0.284, 0.641] |
| **v3** | **42.4%** | **0.661** | **[0.417, 0.991]** |

For a full technical deep-dive, see [walkthrough.md](walkthrough.md).
