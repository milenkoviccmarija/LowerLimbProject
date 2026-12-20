"""Ista podela po osobama, iste odluke i zajednički format rezultata."""

from pathlib import Path

import numpy as np
import pandas as pd

from project_locoD.gait.data import MODES
from project_locoD.gait.metrics import mode_metrics
from project_locoD.gait.model import SEED, sample

__all__ = ["LABELS", "MODES", "ROOT", "SEED", "SUBJECTS", "TRAIN", "fold_ids", "save_modes"]

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / "Ispitanici/Obuka"
SUBJECTS = tuple(f"AB{i:02d}" for i in range(6, 15))
LABELS = ["subject", "trial", "time_s", "truth"]


def fold_ids(people, person, y, seed, limit):
    train = np.flatnonzero(people != person)
    test = np.flatnonzero(people == person)
    if not len(test) or set(y[train]) != set(MODES):
        raise ValueError(f"Nepotpuna podela za {person}")
    return train[sample(y[train], limit, seed)], test


def save_modes(frame, out, name):
    if frame.duplicated(["trial", "time_s"]).any() or not frame.truth.isin(MODES).all():
        raise ValueError("Duplikati ili nestabilne klase u poređenju")
    methods = frame.columns.drop(LABELS)
    rows, tables = [], []
    for method in methods:
        if not frame[method].isin(MODES).all():
            raise ValueError(f"Nepotpune odluke za {method}")
        for person, g in frame.groupby("subject"):
            scores = mode_metrics(g[["truth", method]].rename(columns={method: "mode"}))
            rows.append(dict(method=method, subject=person, **scores))
        mat = pd.crosstab(frame.truth, frame[method]).reindex(index=MODES, columns=MODES, fill_value=0)
        tables.append(mat.rename_axis(columns=None).reset_index().assign(method=method))
    scores = pd.DataFrame(rows)
    summary = scores.groupby("method", sort=False).agg(
        subjects=("subject", "size"),
        windows=("n_steady", "sum"),
        accuracy=("accuracy", "mean"),
        sd=("accuracy", "std"),
        balanced_accuracy=("balanced_accuracy", "mean"),
        macro_f1=("macro_f1", "mean"),
        lw_rd=("lw_rd", "sum"),
        ra_sa=("ra_sa", "sum"),
    )
    summary.to_csv(out / f"{name}.csv")
    scores.to_csv(out / f"{name}_osobe.csv", index=False)
    pd.concat(tables).to_csv(out / f"{name}_matrice.csv", index=False)
    frame.to_parquet(out / f"{name}.parquet", index=False)
    print(summary.to_string(), flush=True)
