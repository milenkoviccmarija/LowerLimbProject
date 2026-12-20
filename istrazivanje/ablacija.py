"""Sedam kombinacija 15 skorova i četiri klasifikatora na istim podelama."""

from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.preprocessing import LabelEncoder

from tri_obelezja.model import decision_rows, describe, fit, load_data, template_data
from tri_obelezja.obelezja import GROUPS, inputs
from tri_obelezja.priprema import read_subject

from .zajednicko import LABELS, SEED, SUBJECTS, TRAIN, fold_ids, save_modes


def combinations_of_scores():
    for size in (1, 2, 3):
        for group in combinations(range(3), size):
            yield "+".join(GROUPS[i] for i in group), [5 * i + j for i in group for j in range(5)]


def predict(model, x):
    scaler, clf = model
    return clf.predict(np.clip(scaler.transform(x), -5, 5))


def evaluate(cache, out, data=None):
    from xgboost import XGBClassifier

    folder = data or cache / "tri"
    folder.mkdir(exist_ok=True, parents=True)
    frames, signals = [], []
    for sub in SUBJECTS:
        if data is None:
            audit, raw = read_subject(sub, TRAIN / sub)
            audit.to_csv(folder / f"{sub}.csv", index=False)
            raw.to_parquet(folder / f"{sub}.parquet", index=False)
        else:
            audit = pd.read_csv(folder / f"{sub}.csv")
        check = pd.read_csv(cache / "imu" / f"{sub}_quality.csv")
        keys = ["trial", "imu_sha256", "conditions_sha256", "status"]
        pd.testing.assert_frame_equal(audit[keys], check[keys])
        meta, z = load_data(sub, folder=folder)
        frames.append(meta[["subject", "trial", "time_s", "truth", "sample"]])
        signals.append(z)
    meta = pd.concat(frames, ignore_index=True)
    z = np.vstack(signals)
    del signals, frames
    ends = decision_rows(meta)
    base = meta.iloc[ends][LABELS].reset_index(drop=True)
    h = describe(z, ends)
    people, y = base.subject.to_numpy(), base.truth.to_numpy(str)
    parts = []
    for index, person in enumerate(SUBJECTS):
        seed = SEED + index
        train, test = fold_ids(people, person, y, seed, 15000)
        # Gustine se iznova uče na svim osobama osim spoljne test osobe.
        templates = template_data(meta, z, (meta.subject != person).to_numpy())
        x = inputs(z, ends, templates)
        result = base.iloc[test].copy()
        for name, cols in combinations_of_scores():
            scores = x[:, cols]
            result[name] = predict(fit(scores[train], y[train]), scores[test])
        svm = fit(x[train], y[train], extended=True)
        result["SVM15"] = predict(svm, x[test])
        extended = np.column_stack([x, h])
        svm = fit(extended[train], y[train], extended=True)
        result["SVM125"] = predict(svm, extended[test])
        forest = ExtraTreesClassifier(n_estimators=100, min_samples_leaf=4, n_jobs=2, random_state=seed)
        result["ExtraTrees"] = forest.fit(x[train], y[train]).predict(x[test])
        encoder = LabelEncoder().fit(y[train])
        model = XGBClassifier(
            n_estimators=80,
            max_depth=5,
            learning_rate=0.1,
            tree_method="hist",
            n_jobs=2,
            random_state=seed,
            eval_metric="mlogloss",
        )
        model.fit(x[train], encoder.transform(y[train]))
        result["XGBoost"] = encoder.inverse_transform(model.predict(x[test]))
        parts.append(result)
        print("TPDS/KAT/CPO", person, len(train), len(test), flush=True)
    save_modes(pd.concat(parts).sort_index(), out, "obelezja")
