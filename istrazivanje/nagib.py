"""Poređenje klasifikacije iz butine sa i bez unakrsno procenjenog nagiba."""

from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor

from project_locoD.gait.experiment import dataset, splits
from project_locoD.gait.model import probabilities, smooth, train_modes

from .zajednicko import LABELS, MODES, SEED, SUBJECTS, save_modes


def predict_modes(x, y, trial, train, test, seed):
    fit = train_modes(x[train], y[train], "thigh", seed)
    p = smooth(probabilities(fit, x[test], MODES), trial[test])
    return np.asarray(MODES)[p.argmax(axis=1)]


def cross_fit(x, people, y, slope, subjects, seed):
    """Za svaki par izostavljenih osoba isti regresor služi u oba smera."""
    ramps = np.isin(y, ["RA", "RD"])
    predictions = {person: np.full(len(y), np.nan) for person in subjects}
    audit = []
    for i, omitted in enumerate([(s,) for s in subjects] + list(combinations(subjects, 2))):
        available = ~np.isin(people, omitted)
        rows = np.flatnonzero(available & ramps)
        ids = np.random.default_rng(seed + i).choice(rows, min(14000, len(rows)), replace=False)
        if not len(ids) or not np.isfinite(slope[ids]).all():
            raise ValueError("Nedostaje trening za regresor")
        model = ExtraTreesRegressor(
            n_estimators=60, min_samples_leaf=5, max_features=0.25, n_jobs=2, random_state=seed + i
        )
        model.fit(x[ids], np.abs(slope[ids]))
        for outer in omitted:
            target = next((s for s in omitted if s != outer), outer)
            idx = people == target
            predictions[outer][idx] = model.predict(x[idx])
            audit.append(
                {
                    "test": outer,
                    "predicted_for": target,
                    "n_train": len(ids),
                    "trained_on": " ".join(np.unique(people[ids])),
                    "seed": seed + i,
                }
            )
    if not all(np.isfinite(v).all() for v in predictions.values()):
        raise ValueError("Nepotpuna unutrašnja podela")
    return predictions, pd.DataFrame(audit)


def evaluate(cache, out):
    meta, x, _ = dataset(cache / "imu", SUBJECTS, "thigh")
    y = meta.truth.to_numpy(str)
    slopes, audit = cross_fit(x, meta.subject.to_numpy(), y, meta.slope_true.to_numpy(), SUBJECTS, SEED)
    audit.to_csv(out / "nagib_podele.csv", index=False)
    chunks = []
    for i, (train, test) in enumerate(splits(meta, "loso")):
        person = meta.subject.iloc[test[0]]
        part = meta.iloc[test][LABELS].copy()
        # Ista dimenzija ulaza za iste početne težine i isti redosled obuke.
        for method, feature in [("A_IMU", np.zeros(len(y))), ("B_IMU_nagib", slopes[person])]:
            xx = np.column_stack([x, feature.astype("float32")])
            part[method] = predict_modes(xx, y, meta.trial.to_numpy(), train, test, SEED + i)
        chunks.append(part.loc[part.truth.isin(MODES)])
        print("Nagib", person, flush=True)
    save_modes(pd.concat(chunks).sort_index(), out, "nagib")
