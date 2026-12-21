# Rainfall occurrence baseline correction

The two heuristic occurrence baselines now count wet days (at least 1 mm) from physical-unit inputs before scaling. A Float32 inverse transform had moved some 1.0 mm inputs just below the boundary. Validation re-selection preserved all tested original decision cutoffs. NEA and USCRN use the same transferred BMKG cutoffs. The corrected BMKG WindowMean cutoff of 0.74 detects 17 of 1,945 wet forecast-lead entries (POD 0.009, FAR 0.638, CSI 0.009, HSS -0.004).

The correction affects the persistence and 30-day window-mean occurrence results in manuscript Table 5 and the supplementary BMKG, NEA and USCRN results. The audit confirmed zero classification flips at the separate 50 mm and 100 mm amount thresholds. Precipitation amount predictions, MAE comparisons, the matched controls and neural occurrence probabilities are unchanged.

The `analysis/occurrence_correction.csv` file compares the original and corrected A/B/C and B sensitivity summaries. `analysis/occurrence_scope.json` counts changed scores and alerts by station and method. The NEA frozen and expanded NEA entries repeat the same target set. `score_entries_changed` includes entries with missing targets, while `alerts_changed` counts only entries with observed targets.

Release v1.0.0 and the v1 extension ZIPs are historical snapshots. Use the corrected aggregate occurrence CSVs and the v2 archives for the manuscript. The original training scripts are under `executed_source/`; the files in the main directory implement the scoring correction. The original public grids, weights and frozen threshold metadata from v1.0.0 are still inputs for fresh inference. Full B-fold reproduction requires separately obtained BMKG data.

After extracting the expanded v2 archive, verify the public results with `python Benedict_eksperimen/validasi_hujan_publik_20261215/audit_results.py` and `python Benedict_eksperimen/penguatan_20261215/audit_expansion.py`. The one-off `correct_baseline_occurrence.py` reproduces the score refresh from original histories and archived predictions, using frozen decision cutoffs. Use a scratch copy because it rewrites occurrence files.
