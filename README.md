# Batam weather forecasting: aligned retraining and continuation controls

Research code for **Controlled Public-Data Continuation for Federated Weather Forecasting in Batam** (original release title: Centralized and Federated Learning with Public-Data Fine-Tuning for Batam Weather Forecasting).

Authors: Yefta Christian (corresponding author), Benedict, Herman, Mangapul Siahaan, Muhammad Jufri.
Contact: yefta@uib.ac.id.

This repository documents the completed retrospective rerun, not an untouched prospective test. It compares CL, FL, four equal-budget continuation controls, and three simple baselines using seeds42–46. Original runs used a TeslaT4 in Colab, Python3.13.18, PyTorch2.14.1+cu130, NumPy2.4.6 and cuDNN92900.

## Current manuscript reproduction package

Use the [corrected expanded v2 archive](Benedict_eksperimen/penguatan_20261215/artifacts/expanded-validation-v2.zip) and its [checksum](Benedict_eksperimen/penguatan_20261215/ARTIFACT.json). The [occurrence correction audit](Benedict_eksperimen/lanjutan_20261210/OCCURRENCE_CORRECTION.md) documents the corrected wet-day scores of Persistence and WindowMean, including manuscript Table 5 and supplementary BMKG, NEA and USCRN results. The v1.0.0 release preserves original inputs and training outputs, and the v1 extension archives preserve the historical occurrence results. The [NEA-only v2 archive](Benedict_eksperimen/validasi_hujan_publik_20261215/artifacts/frozen-public-rain-v2.zip) is also available.


## What is provided

- The exact executed training, alignment and analysis sources, with a frozen protocol.
- Thirteen aligned Open-Meteo client/public series and aggregate scientific results for A, B and C.
- A versioned release asset containing the archived Open-Meteo inputs, all60 grid-trained neural checkpoints, training histories, environment records, and A/C grid predictions and targets.
- File manifests and a local verification script. No Zenodo deposit or DOI has been created.

**Station-data boundary:** BMKG exports, the two aligned BMKG series, and all foldB per-window predictions/targets are excluded. Persistence outputs can reveal station readings, so these are also withheld. Aggregate published station metrics remain included. The public package alone cannot independently recompute the station metrics or the full27-test family for B. See [DATA_ACCESS.md](DATA_ACCESS.md).

## Quick verification

1. Clone this repository and install `requirements-analysis.txt` in a separate environment.
2. Download `batam-weather-artifacts-v1.0.0.zip` from the repository's v1.0.0 release and extract it into the repository root, preserving relative paths. Compare its SHA-256 with `RELEASE_ASSETS.json` first.
3. Run `python verify_public_artifacts.py`. This checks file hashes,60 model-file paths, completed seed metadata and recomputes every available A/C per-seed MAE from the stored predictions.
4. Optional with PyTorch installed: `python verify_public_artifacts.py --check-model` additionally loads one saved GPU-trained model on CPU and checks a small A input batch against its archived predictions. Inference across library/device versions can differ slightly.

Verification of stored predictions is different from retraining. See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for the distinction and full-data requirements.

## Scientific limits

The original A–C test periods had already been examined. Seven neighbouring zones have modest heterogeneity, and the original comparison evaluated one physical station. The later reserved NOAA extension adds five sites for temperature/RH; it does not establish external rainfall benefit. CL/FL base budgets differ; only the paired continuation budgets match. Raw-data locality does not establish formal privacy, and no operational warning performance is claimed. Archived requests do not identify a pinned historical API backend or prove real-time availability.

## Licensing and attribution

Open-Meteo API data are attributed under CC BY4.0; see [DATA_ACCESS.md](DATA_ACCESS.md) for sources and transformations. A software license has not yet been specified by the authors. This statement grants no new blanket license over source code, model outputs, or third-party station data. No publisher PDFs, credentials, browser outputs, or manuscript drafts are included.


## Reserved NOAA validation extension

The 14 December 2026 extension evaluates frozen models at five additional NOAA sites and the original-site diagnostic. It reports no significant public-versus-client continuation benefit for temperature/RH, and quarantines unverifiable rainfall. See [protocol, full results and reproduction instructions](Benedict_eksperimen/validasi_noaa_20261214/README.md). Original v1.0.0 results are unchanged.


## Public-gauge rainfall validation — 15 December 2026

A separate follow-up evaluates 30 frozen B-fold checkpoints against five quality-screened NEA rainfall gauges, with 53–58 valid daily targets each. Pooled public-versus-client continuation has 1.66% lower mean window-MAE, but the individual 95% interval spans zero and Holm-adjusted p=1; the benefit is not statistically established. The public artifact reproduces all 275 valid target sums and stored-prediction metrics without MSS or BMKG exports. See [protocol, source checks, complete results and frozen public artifact](Benedict_eksperimen/validasi_hujan_publik_20261215/README.md).


## Expanded rainfall validation and matched-origin controls (15 December 2026)

[Expanded validation](Benedict_eksperimen/penguatan_20261215/README.md) adds eight USCRN gauges, eight ERA5 cells, July 2024–November 2026, 5,646 complete nonfreezing station-day targets, a fixed ExtraTrees comparator and ten same-device matched-source continuation arms. Original FL-publicFT/clientFT pooled window-MAE changes by -1.52% (45-test Holm p<0.001); ridge remains better, with FL-publicFT having 3.14% higher loss. Point forecasts miss the 96 gauge-day events at >=50 mm, so no extreme-warning utility is established. The failed Asian ISD coverage screen is retained. This is a separate historical stress test; the earlier NEA null result is unchanged.

The 26 MB public archive contains raw USCRN/ERA5 snapshots, licensed NEA targets, frozen predictions and paired-control weights. Its independent audit passes without MSS or BMKG exports. Restricted BMKG per-window data and losses, manuscripts, publisher PDFs, credentials, and the 118 MB ExtraTrees fitted object are excluded; the fixed tree fit is reproducible from the original public grid training series.
