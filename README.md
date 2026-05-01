# SLS REGAL Phase 3 Analysis

This project provides a Bayesian framework for estimating the true Hazard Ratio (HR) of the SELLAS Life Sciences (SLS) REGAL Phase 3 clinical trial based on publicly available data points.

## Project Structure

- `sls_regal_simulator.py`: Monte Carlo engine for simulating trial scenarios.
- `sls_regal_bayesian.py`: Bayesian inference engine for HR posterior estimation.
- `walkthrough.md`: Detailed documentation of the study design, statistical methodology, and interpretation of results.

## Getting Started

1. Install dependencies:
   ```bash
   pip install numpy scipy matplotlib lifelines
   ```
2. Run the analysis:
   ```bash
   python sls_regal_bayesian.py
   ```

For a full technical deep-dive, see [walkthrough.md](walkthrough.md).
