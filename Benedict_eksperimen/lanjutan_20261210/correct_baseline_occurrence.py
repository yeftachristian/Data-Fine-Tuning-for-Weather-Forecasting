"""Refresh archived heuristic occurrence scores from the original daily inputs."""
from pathlib import Path
import argparse
import json

import numpy as np
import pandas as pd

from audit_table5_occurrence import occurrence, rain_history, score

METHODS = ("Persistence", "WindowMean")
METRICS = ("POD", "FAR", "CSI", "HSS")


def daily(path):
    return pd.read_csv(path, index_col="label_date", parse_dates=True)


def inputs(archive, sources):
    sites = list(sources)
    origins = archive["origins"]
    return rain_history(sources, sites, np.tile(origins, len(sites)),
                        np.repeat(np.arange(len(sites)), len(origins)))


def update_prediction(path, probs):
    with np.load(path) as source:
        payload = dict(source)
    previous = payload["prob"]
    if previous.shape != probs.shape:
        raise ValueError(f"Prediction shape mismatch in {path}")
    payload["prob"] = probs.astype(previous.dtype)
    key = "thr" if "thr" in payload else "threshold"
    threshold = float(payload[key])
    np.savez_compressed(path, **payload)
    return previous, threshold, payload["pred"]


def record_counts(csv, mask, metrics):
    assert mask.any()
    for key, value in metrics.items():
        if key in csv:
            csv.loc[mask, key] = np.nan if value is None else value


def correct_nea(root, audit):
    output = root / "results"
    predictions = output / "predictions"
    with np.load(predictions / "truths.npz") as archive:
        sites, targets = archive["stations"].tolist(), archive["primary"]
        history = inputs(archive, {s: daily(root / "daily" / f"{s}_era5.csv") for s in sites})
    table_path = output / "rain_events_seed.csv"
    table = pd.read_csv(table_path, dtype={"station": str})
    for method in METHODS:
        probabilities = score(history, method)
        before, threshold, _ = update_prediction(predictions / f"{method}.npz", probabilities)
        refresh_table(table, "NEA frozen", sites, method, targets, probabilities,
                      before, threshold, audit)
    table.to_csv(table_path, index=False)


def refresh_table(table, dataset, sites, method, truth, probabilities, before, threshold, audit):
    shape = truth.shape
    for i, site in enumerate(sites):
        old = before.reshape(shape)[i]
        new = probabilities.reshape(shape)[i]
        target = truth[i]
        mask = (table.station == site) & (table.method == method)
        old_metrics = occurrence(target, old, threshold)
        metrics = occurrence(target, new, threshold)
        assert int((table.loc[mask, "hits"] == old_metrics["hits"]).sum()) == int(mask.sum())
        record_counts(table, mask, metrics)
        if "Brier" in table:
            valid = np.isfinite(target)
            brier = float(np.mean((new[valid].astype(float) - (target[valid] >= 1)) ** 2))
            table.loc[mask, "Brier"] = brier
            table.loc[mask, "Brier_skill"] = 1 - brier / table.loc[mask, "climatology_Brier"]
        audit.append(dict(dataset=dataset, station=site, method=method,
                          score_entries_changed=int(np.count_nonzero(old != new)),
                          alerts_changed=int(np.count_nonzero(np.isfinite(target) & ((old >= threshold) != (new >= threshold)))),
                          contingency_changed=old_metrics != metrics))


def correct_expansion(root, nea, original, audit):
    output = root / "results"
    pred = output / "predictions"
    path = output / "occurrence.csv"
    table = pd.read_csv(path, dtype={"station": str})
    heavy_path = output / "heavy_by_lead.csv"
    heavy = pd.read_csv(heavy_path, dtype={"station": str})
    for dataset in ("USCRN", "NEA", "BMKG"):
        file = pred / f"{dataset}__truth.npz"
        if not file.exists():
            continue
        with np.load(file) as archive:
            targets, sites = archive["truth"], archive["stations"].tolist()
            if dataset == "BMKG":
                source = {"Hang Nadim": daily(original / "data_aligned/bmkg_primary.csv")}
            else:
                directory = root / "uscrn_daily" if dataset == "USCRN" else nea / "daily"
                source = {s: daily(directory / f"{s}_era5.csv") for s in sites}
            history = inputs(archive, source)
        subset = table[table.dataset == dataset].copy()
        for method in METHODS:
            probabilities = score(history, method)
            before, threshold, amounts = update_prediction(pred / f"{dataset}__{method}.npz", probabilities)
            refresh_table(subset, dataset, sites, method, targets, probabilities, before, threshold, audit)
            exact_amounts = history[:, -1] if method == "Persistence" else history.mean(axis=1)
            amounts = amounts.reshape(targets.shape)
            exact_amounts = np.broadcast_to(exact_amounts.reshape(targets.shape[:2] + (1,)), targets.shape)
            for level in (50, 100):
                flips = np.isfinite(targets) & ((amounts >= level) != (exact_amounts >= level))
                if not flips.any():
                    continue
                for i, j in zip(*np.where(flips.any(axis=1))):
                    target = targets[i, :, j]
                    mask = ((heavy.dataset == dataset) & (heavy.station == sites[i])
                            & (heavy.method == method) & (heavy.lead == j + 1) & (heavy.threshold_mm == level))
                    metrics = occurrence(target / level, exact_amounts[i, :, j] / level, 1)
                    record_counts(heavy, mask, metrics)
                audit.append(dict(dataset=dataset, method=method, heavy_threshold=level,
                                  alerts_changed=int(flips.sum())))
        table.loc[subset.index, subset.columns] = subset
    table.to_csv(path, index=False)
    if any("heavy_threshold" in row for row in audit):
        heavy.to_csv(heavy_path, index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True,
                        help="Workspace or extracted reproduction folder")
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    base = args.root / "Benedict_eksperimen"
    nea = base / "validasi_hujan_publik_20261215"
    expansion = base / "penguatan_20261215"
    original = base / "lanjutan_20261210"
    audit = []
    correct_nea(nea, audit)
    correct_expansion(expansion, nea, original, audit)
    args.report.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    effects = pd.DataFrame(audit)
    print(effects.groupby(["dataset", "method"])[["score_entries_changed", "alerts_changed"]].sum().to_string())
    print("Heavy threshold effects:", [row for row in audit if "heavy_threshold" in row])


if __name__ == "__main__":
    main()
