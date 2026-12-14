# Reserved NOAA transfer validation, 14 December 2026

This extension evaluates the **30 frozen B-fold weights** from release v1.0.0. No NOAA measurements were used to fit model parameters, scalers, ridge alpha, or thresholds. This is a historically reserved, retrospective hindcast; it is not a public preregistration or an operational test.

## Findings

The fixed list contains eight physical sites. Six had 2026 GHCNh files, including the original Hang Nadim site and five additional sites. Tengah and Kluang returned 404 and were not replaced. Target dates are 1 October–30 November 2026, with 55 forecast origins (1 October–24 November) and September context. Valid temperature/RH coverage is 57–58 of 61 target dates per available station.

All 30 neural checkpoints were checked on the archived paired-grid evaluation against the original GPU predictions: maximum absolute physical differences were below 0.001; original-training ridge reconstruction also passed. `results/cpu_gpu_equivalence.json` records individual differences.

Equal-station, per-origin pooled FL-publicFT versus FL-clientFT window-MAE is 1.057842 versus 1.060181 °C (−0.220594%, individual 95% block interval [−2.497901, 2.171447]) for temperature, and 5.062097 versus 5.046721 percentage points (+0.304687%, interval [−0.712105, 1.437124]) for RH. Both Holm-adjusted p=1. No primary contrast passes the prespecified decision rule. These results do not show equivalence or confirm external rainfall benefit.

## Rainfall exclusion and protocol history

`protocol.json` and SHA file were frozen before measurements were fetched and outcomes inspected. `protocol_amendment_pre_inference.json` was frozen after coverage/QC inspection but before model inference. It clarifies the family of 72 hypotheses (3 contrasts × 3 variables × 7 additional sites plus their pool; Hang Nadim diagnostic only), and quarantines source-412 rainfall. Changi contains repeated unflagged implausible accumulations, including 1469.9 mm/24h; Senai also uses source 412, and other available sites do not report rain. No affected rain values were silently clipped, corrected, treated as zero, or used for inference. No station-input windows remain eligible. `rain_quality_audit.json` records counts/ranges/sources. This conservative exclusion means external rainfall replication remains unresolved.

## Reproduce from the public daily snapshot

1. Extract the original release-v1.0.0 artifact at repository root (see repository REPRODUCIBILITY.md). It supplies the trained weights and original grid training inputs; no BMKG files are needed for this extension.
2. Install numpy, pandas, scikit-learn, scipy and torch. Recorded versions are in `results/environment.json` (NumPy/PyTorch), with original release environment records retained. Different BLAS/framework builds can cause small differences.
3. Run `python Benedict_eksperimen/validasi_noaa_20261214/evaluate_frozen.py`. It reconstructs the B scaler/ridge using original grid training data and saved alpha, loads the frozen weights, and evaluates the frozen daily CSVs. The optional legacy CPU/GPU comparison runs only when the locally retained original paired-grid diagnostic files exist. Public reproduction does not need those files. New prediction files and metrics are written under results; compare the original recorded files before overwriting them.
4. `fetch_raw.py` can retrieve upstream files and compare SHA-256 against the original retrieval. NOAA's current-year files are mutable; a later download may differ. `prepare_daily.py` rebuilds daily values only from verified original raw snapshots. Preserve the archived daily CSVs when raw hashes differ. The local full validation ZIP retains the original raw snapshots; GitHub contains their URLs/hashes and processed daily snapshots.

## Interpretation and provenance

GHCNh replaces discontinued ISD updates. Temperature/RH use observations at or before local UTC+7 07/13/18 within 30 minutes and weights (2,1,1)/4; all components and documented quality checks must pass. RH is flagged D (derived from temperature/dew point). ERA5 is explicitly requested through Open-Meteo at station coordinates; archived response coordinates are retained. Five additional sites use only three ERA5 cells, including one shared by Changi/Seletar/Paya Lebar. The original archive backend was not pinned, so this changes both temporal and source/input support. Assimilation/reanalysis dependence and availability delays prevent a claim of independent operational forecasts. Nearby stations and overlap with public-continuation regions limit spatial generalization.

Errors average leads, then seeds, then available stations for each origin. Inference uses dates as the sampling unit, not seed×lead×station pseudo-replicates. Missing hypotheses remain p=1 in the fixed family; 40 paired dates are required. Individual block intervals are not simultaneous intervals. All station/variable/contrast results, including unavailable rain and non-significant effects, are retained. The short, single-season sample has limited power.

Official sources: https://www.ncei.noaa.gov/products/global-historical-climatology-network-hourly ; https://noaa-ghcnh-pds.s3.amazonaws.com/hourly/doc/ghcnh_DOCUMENTATION.pdf ; https://registry.opendata.aws/noaa-ghcnh/ ; https://open-meteo.com/en/docs/historical-weather-api . Open-Meteo data require CC BY 4.0 attribution; acknowledge NOAA/NCEI for GHCNh. This addition assigns no new software licence.

`Supplementary Table S1.md` preserves the original full rain-occurrence table moved from the main article to keep the paper within ten pages. Original numeric findings are unchanged.
