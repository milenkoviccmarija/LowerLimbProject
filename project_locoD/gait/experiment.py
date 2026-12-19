"""Group-disjoint evaluation and final model fitting."""
from __future__ import annotations

import json
import platform
from importlib.metadata import version
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import LeaveOneGroupOut, StratifiedGroupKFold

from .data import HZ, HOP, WIDTH, CUTOFF, MODES, digest
from .model import (PROFILES, SEED, THRESHOLD, calibrate, fit_pipeline, matrix,
                    predict, probabilities, smooth, train_modes)


def splits(meta, protocol):
    if protocol == "loso":
        groups = meta.subject.to_numpy()
        if len(np.unique(groups)) < 2:
            raise ValueError("LOSO needs at least two real subjects")
        cv = LeaveOneGroupOut()
    elif protocol == "recording":
        groups = meta.recording.to_numpy()
        cv = StratifiedGroupKFold(5)
    else:
        raise ValueError(protocol)
    for train, test in cv.split(meta, meta.truth, groups):
        if set(meta.recording.iloc[train]) & set(meta.recording.iloc[test]):
            raise ValueError("Source recording leakage")
        yield train, test


def dataset(cache, subjects, profile):
    frames, xs, quality = [], [], []
    for subject in subjects:
        df = pd.read_parquet(cache / f"{subject}.parquet")
        with np.load(cache / f"{subject}.npz") as data:
            x = matrix(data, profile)
        if len(df) != len(x) or set(df.subject) != {subject} or not np.isfinite(x).all():
            raise ValueError(f"Inconsistent features for {subject}")
        frames.append(df)
        xs.append(x)
        quality.append(pd.read_csv(cache / f"{subject}_quality.csv"))
    meta = pd.concat(frames, ignore_index=True)
    if profile == "offline":
        meta[["time_s", "truth", "slope_true"]] = meta[["center_time", "center_truth", "center_slope"]].to_numpy()
        meta = meta.astype({"time_s": float, "slope_true": float})
    meta = meta.drop(columns=["label", "center_time", "center_truth", "center_slope"])
    return meta, np.vstack(xs), pd.concat(quality, ignore_index=True)


def inner_split(meta, train, fold):
    subjects = np.unique(meta.subject.iloc[train])
    if len(subjects) > 1:
        validation = meta.subject.iloc[train].to_numpy() == subjects[fold % len(subjects)]
        return train[~validation], train[validation]
    a, b = next(splits(meta.iloc[train], "recording"))
    return train[a], train[b]


def run_profile(cache, subjects, out, model_dir, protocol, profile):
    meta, x, quality = dataset(cache, subjects, profile)
    quality.to_csv(out / "quality.csv", index=False)
    y = meta.truth.to_numpy(str)
    slope = meta.slope_true.to_numpy(float)
    trial = meta.trial.to_numpy()
    results, assignments, temps = [], [], []
    for fold, (train, test) in enumerate(splits(meta, protocol)):
        name = str(meta.subject.iloc[test[0]]) if protocol == "loso" else str(fold + 1)
        seed = SEED + fold
        if profile in ("full", "thigh"):
            a, b = inner_split(meta, train, fold)
            fit = train_modes(x[a], y[a], profile, seed)
            temp = calibrate(fit, x[b], y[b], trial[b])
            temps.append(temp)
            model = fit_pipeline(x[train], y[train], slope[train], trial[train], profile, seed, temp)
            pred = predict(model, x[test], trial[test])
            calibration = set(meta.recording.iloc[b])
        else:
            fit = train_modes(x[train], y[train], profile, seed)
            p = smooth(probabilities(fit, x[test], MODES), trial[test])
            pred = pd.DataFrame({"mode": np.array(MODES)[p.argmax(axis=1)]})
            temp, calibration = None, set()
        pred.index = test
        pred["fold"] = name
        results.append(pred)
        for part, idx in (("train", train), ("test", test)):
            for rec in sorted(set(meta.recording.iloc[idx])):
                assignments.append((name, rec, part, rec in calibration, temp))
        active = np.isin(y[test], MODES)
        accuracy = np.mean(pred["mode"].to_numpy()[active] == y[test][active])
        print(f"{protocol} {profile} {name}: {accuracy:.2%}", flush=True)

    pred = pd.concat(results).sort_index()
    if not pred.index.equals(meta.index):
        raise ValueError("Out-of-fold predictions do not cover each row exactly once")
    out_frame = pd.concat([meta, pred], axis=1)
    out_frame.to_parquet(out / f"predictions_{profile}.parquet", index=False)
    pd.DataFrame(assignments, columns=["fold", "recording", "part", "used_for_temperature", "temperature"]).to_csv(
        out / f"splits_{profile}.csv", index=False)
    if temps and model_dir is not None:
        model_dir.mkdir(parents=True, exist_ok=True)
        model = fit_pipeline(x, y, slope, trial, profile, SEED, float(np.median(temps)))
        model.update(subjects=list(subjects), sklearn=version("scikit-learn"),
                     train_hashes=set(quality.imu_sha256.dropna()), width=WIDTH, hop=HOP, hz=HZ)
        joblib.dump(model, model_dir / f"{profile}.joblib", compress=3)


def configuration(subjects, profiles, protocol):
    return dict(subjects=subjects, profiles=profiles, protocol=protocol, seed=SEED, hz=HZ,
                window_samples=WIDTH, step_samples=HOP, cutoff_hz=CUTOFF, confidence_threshold=THRESHOLD,
                sensors={p: PROFILES[p] for p in profiles},
                code_sha256={p.name: digest(p) for p in sorted(Path(__file__).parent.glob("*.py"))},
                python=platform.python_version(), packages={pkg: version(pkg) for pkg in
                ["mat-io", "numpy", "scipy", "pandas", "pyarrow", "scikit-learn", "joblib", "matplotlib"]})


def evaluate(cache, subjects, out, model_dir, protocol, profiles):
    if "full" not in profiles:
        raise ValueError("The full profile is required for the end-to-end report")
    out.mkdir(parents=True, exist_ok=True)
    config = configuration(subjects, profiles, protocol)
    (out / "run.json").write_text(json.dumps(config, indent=2) + "\n")
    for profile in profiles:
        run_profile(cache, subjects, out, model_dir, protocol, profile)
