# Reproducing the experiments

The relative directory layout is retained so the executed sources stay byte-identical. The training environments record code/protocol SHA-256 values; the release contains no CPU/GPU mixture in its reported runs.

## Level1: inspect the completed public grid results

Extract the versioned release asset at repository root and run `python verify_public_artifacts.py`. This uses stored grid predictions and requires no BMKG files and no neural retraining. It recomputes A/C MAE for nine methods (five seeds for neural arms, deterministic baselines). Public aggregate B results can be inspected but not independently recomputed without station data.

## Level2: full data preparation and retraining

Obtain the authorized station exports described in DATA_ACCESS.md. Keep them local. Install the research dependencies in an isolated environment. `requirements-analysis.txt` records the local analysis versions. `requirements-gpu-core-recorded.txt` inside the experiment directory records the original GPU core versions, but the Colab versions of pandas, scikit-learn and openpyxl were not captured. Exact environment replication and bitwise neural retraining are therefore not guaranteed.

Build the aligned data with:

```shell
python Benedict_eksperimen/lanjutan_20261210/aligned_data.py
python Benedict_eksperimen/lanjutan_20261210/check_alignment.py
```

The original GPU entry point reads both station aligned files even for foldA. Both must exist before using that unchanged entry point. To conduct a fresh retraining, do not place the archived `runs_gpu` directory from the release in the new training checkout: existing checkpoint files are reused. Keep one separate checkout for inspecting the saved results and another for fresh training.

```shell
python Benedict_eksperimen/lanjutan_20261210/run_training_gpu.py --fold A --threads 2
python Benedict_eksperimen/lanjutan_20261210/run_training_gpu.py --fold B --threads 2
```

Both folds must finish all seeds before:

```shell
python Benedict_eksperimen/lanjutan_20261210/analyze_new_runs.py
```

The analysis entry point requires the station truth and prediction files as well as grid outputs and refuses incomplete same-environment runs. Neural retraining is computational work; it was not repeated merely to prepare this repository. GPU resume records capture CPU RNG only, so restart an incomplete GPU seed from initialization instead of asserting exact resumed GPU training.

## Interpretation

An exact recomputation from saved predictions does not establish an independent test. Primary tests average over forecast origin dates, use DM-HLN with lag6 and Holm correction over27 comparisons per dataset. Bootstrap intervals are conditional on fitted models. Further details and matched continuation budgets are in protocol.json.
