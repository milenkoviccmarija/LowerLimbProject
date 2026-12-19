"""Secondary study: identify intervals from a history of short IMU summaries."""
import joblib
import numpy as np
import pandas as pd

from .data import HOP, HZ, MODES
from .experiment import dataset, splits
from .model import SEED, THRESHOLD, fit_classifier, probabilities, sample, smooth


def history(x, trial):
    # The last 26 columns of each sensor block contain 16 short-window
    # mean/std values and 10 gravity descriptors. Retain only mean and std.
    short = x.reshape(len(x), 3, -1)[:, :, -26:-10].reshape(len(x), -1)
    rows = np.arange(len(x))
    first = np.maximum.accumulate(np.where(np.r_[True, trial[1:] != trial[:-1]], rows, 0))
    return np.column_stack([short[np.maximum(first, rows - i)] for i in range(0, 19, 3)])


def fit_history(x, y, seed):
    phase = np.where(np.isin(y, MODES), "ACTIVE", y)
    ids = sample(phase, 48000, seed)
    return fit_classifier(x[ids], phase[ids], seed, epochs=18)


def apply_history(pred, fitted, x, trial):
    result = pred.copy()
    order = np.array(["ACTIVE", "TRANS", "OTHER"])
    scores = smooth(probabilities(fitted, x, order), trial, weight=0.8)
    phase = order[scores.argmax(axis=1)]
    result["phase"] = phase
    result["transition_score"] = scores[:, 1]
    result["state"] = np.where(phase == "ACTIVE", pred["mode"], phase)
    low = pred.mode_confidence < THRESHOLD
    result["decision"] = np.where((phase == "ACTIVE") & low, "UNKNOWN", result.state)
    result["slope_deg"] = np.select(
        [result.decision == "RA", result.decision == "RD", result.decision == "LW"],
        [result.ramp_magnitude, -result.ramp_magnitude, 0.], default=np.nan)
    return result


def compare_history(cache, subjects, out, model_dir, protocol):
    meta, x, _ = dataset(cache, subjects, "full")
    pred = pd.read_parquet(out / "predictions_full.parquet")
    if not meta[["trial", "time_s", "truth"]].equals(pred[["trial", "time_s", "truth"]]):
        raise ValueError("Window order differs from the original run")
    trial, y = meta.trial.to_numpy(), meta.truth.to_numpy(str)
    ctx = history(x, trial)
    del x
    results = []
    for fold, (train, test) in enumerate(splits(meta, protocol)):
        fitted = fit_history(ctx[train], y[train], SEED + fold)
        result = apply_history(pred.iloc[test], fitted, ctx[test], trial[test])
        results.append(result)
        print("History", fold + 1, (result.state == result.truth).mean(), flush=True)
    pd.concat(results).sort_index().to_parquet(out / "predictions_history.parquet", index=False)
    if model_dir is not None:
        joblib.dump(fit_history(ctx, y, SEED), model_dir / "history.joblib", compress=3)
