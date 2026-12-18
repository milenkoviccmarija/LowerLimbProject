"""Stress test for ramp regression on an unseen person AND an unseen incline."""
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor

from .experiment import dataset
from .model import SEED


def angle_splits(subjects, degrees):
    for person in np.unique(subjects):
        for angle in np.unique(degrees):
            train = np.flatnonzero((subjects != person) & (degrees != angle))
            test = np.flatnonzero((subjects == person) & (degrees == angle))
            if len(test) and len(train):
                yield person, angle, train, test


def unseen_angles(cache, subjects, out):
    meta, x, _ = dataset(cache, subjects, "full")
    mask = meta.truth.isin(["RA", "RD"]).to_numpy()
    x = x[mask]
    degrees = np.abs(meta.slope_true.to_numpy()[mask])
    people = meta.subject.to_numpy()[mask]
    rows = []
    for person, angle, train, test in angle_splits(people, degrees):
        sample = np.random.default_rng(SEED).choice(train, min(len(train), 8000), replace=False)
        reg = ExtraTreesRegressor(n_estimators=32, min_samples_leaf=5, max_features=0.25,
                                  random_state=SEED, n_jobs=3)
        reg.fit(x[sample], degrees[sample])
        estimate = reg.predict(x[test])
        rows.append(dict(subject=person, omitted_deg=angle, n=len(test),
                         outside_range=angle < degrees[train].min() or angle > degrees[train].max(),
                         mean_estimate=estimate.mean(), mae_deg=np.abs(estimate-angle).mean(),
                         median_mae_deg=abs(np.median(degrees[train])-angle)))
    results = pd.DataFrame(rows)
    results.to_csv(out / "unseen_angles.csv", index=False)
    return results
