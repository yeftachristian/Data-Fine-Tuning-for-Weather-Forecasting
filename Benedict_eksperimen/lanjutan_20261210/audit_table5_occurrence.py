"""Recompute the Table 5 heuristic event scores from unscaled rainfall histories."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd



def rain_history(sources, names, origins, site_ids):
    history = np.empty((len(origins), 30), dtype=float)
    dates = pd.DatetimeIndex(origins).to_numpy(dtype="datetime64[D]")
    days = dates[:, None] - np.arange(30, 0, -1).astype("timedelta64[D]")
    for index, name in enumerate(names):
        selected = site_ids == index
        series = sources[name].precipitation.ffill()
        assert series.index.is_unique
        history[selected] = series.reindex(days[selected].ravel()).to_numpy().reshape(-1, 30)
    assert np.isfinite(history).all()
    return history


def score(history, method):
    wet = history >= 1
    per_origin = wet.mean(axis=1) if method == "WindowMean" else wet[:, -1]
    return np.repeat(per_origin[:, None], 7, axis=1)


def occurrence(y, p, threshold):
    valid = np.isfinite(y)
    wet, issued = y[valid] >= 1, p[valid] >= threshold
    hits, alarms, misses, correct = [
        int(v.sum()) for v in (wet & issued, ~wet & issued, wet & ~issued, ~wet & ~issued)
    ]

    def ratio(a, b):
        return a / b if b else None

    return dict(
        hits=hits, false_alarms=alarms, misses=misses, correct_negatives=correct,
        POD=ratio(hits, hits + misses), FAR=ratio(alarms, hits + alarms),
        CSI=ratio(hits, hits + alarms + misses),
        HSS=ratio(2 * (hits * correct - alarms * misses),
                  (hits + misses) * (misses + correct) + (hits + alarms) * (alarms + correct)),
    )


def validation_threshold(y, p):
    best, threshold = -np.inf, 0.5
    for candidate in np.arange(1, 100) / 100:
        hss = occurrence(y, p, candidate)["HSS"]
        if hss is None:
            continue
        if hss > best + 1e-12 or (
            abs(hss - best) <= 1e-12 and abs(candidate - 0.5) < abs(threshold - 0.5)
        ):
            best, threshold = hss, float(candidate)
    return threshold, float(best)


def main():
    import aligned_data as data
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent

    def read(path):
        return pd.read_csv(path, index_col="label_date", parse_dates=True)

    zones = {
        file.stem[7:]: read(file) for file in sorted((root / "data_aligned").glob("client_*.csv"))
    }
    station = read(root / "data_aligned/bmkg_primary.csv")
    results = []
    for fold_id in ("A", "B"):
        fold = data.make_fold(zones, {}, station if fold_id == "B" else None)
        val = fold["val"]
        val_raw = rain_history(zones, val["names"], val["t0"], val["sid"])
        val_inverse = fold["space"].inverse_targets(val["X"][:, :, :3])[:, :, 2]
        pred_dir = root / "runs_gpu" / fold_id / "predictions"
        station_zero = read(root / "data_aligned/bmkg_8888_zero.csv")
        for dataset in (("A", "C") if fold_id == "A" else ("B", "B_grid_paired", "B_8888_zero")):
            sources = ({"Hang Nadim": station} if dataset == "B"
                       else {"Hang Nadim": station_zero} if dataset == "B_8888_zero" else zones)
            with np.load(pred_dir / f"{dataset}__truth.npz") as truth:
                y = truth["truth"][:, :, 2]
                raw = rain_history(sources, truth["names"], truth["t0"], truth["sid"])
            for method in ("WindowMean", "Persistence"):
                old_threshold, old_hss = validation_threshold(val["truth"][:, :, 2], score(val_inverse, method))
                threshold, hss = validation_threshold(val["truth"][:, :, 2], score(val_raw, method))
                corrected = score(raw, method)
                with np.load(pred_dir / f"{dataset}__{method}__sdet.npz") as old:
                    assert old_threshold == float(old["thr"])
                    old_score = old["prob"]
                    amount = old["pred"][:, 0, 2]
                old_metrics = occurrence(y, old_score, old_threshold)
                results.append(dict(
                    dataset=dataset, method=method, origins=len(y), valid=int(np.isfinite(y).sum()),
                    threshold_before=old_threshold, threshold=threshold,
                    validation_HSS_before=old_hss, validation_HSS=hss,
                    max_score_before=float(old_score.max()), max_score=float(corrected.max()),
                    windows_amount_ge_1=int((amount >= 1).sum()),
                    **{f"before_{key}": value for key, value in old_metrics.items()},
                    **occurrence(y, corrected, threshold),
                ))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    windowmean = next(r for r in results if r["dataset"] == "B" and r["method"] == "WindowMean")
    assert windowmean["before_hits"] == 0 and windowmean["hits"] == 17
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
