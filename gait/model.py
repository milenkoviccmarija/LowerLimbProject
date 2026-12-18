"""Signal-only models. Training metadata never enters the feature matrix."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from .data import HOP, HZ, MODES, SENSORS

SEED = 42
THRESHOLD = 0.75
PROFILES = {
    "baseline": ("thigh",),
    "thigh": ("thigh",),
    "pair": ("thigh", "shank"),
    "full": SENSORS,
    "offline": SENSORS,
}


def matrix(features, profile):
    if profile == "baseline":
        return features["thigh"][:, :32]
    return np.column_stack([features[s] for s in PROFILES[profile]])


def sample(y, n, seed):
    """Select up to n examples with approximately equal support per class."""
    rng = np.random.default_rng(seed)
    unique = np.unique(y)
    groups = [np.flatnonzero(y == label) for label in unique]
    selected = [rng.choice(g, min(len(g), n // len(groups)), replace=False) for g in groups]
    return rng.permutation(np.concatenate(selected))


def fit_classifier(x, y, seed, baseline=False, epochs=18):
    if baseline:
        model = ExtraTreesClassifier(n_estimators=80, min_samples_leaf=4,
                                     random_state=seed, class_weight="balanced", n_jobs=3)
        return None, model.fit(x, y)
    scaler = StandardScaler().fit(x)
    scaled = np.clip(scaler.transform(x), -6, 6)
    model = MLPClassifier(hidden_layer_sizes=(64, 32), alpha=0.20, batch_size=min(len(y), 256),
                          random_state=seed, learning_rate_init=0.003)
    classes = np.unique(y)
    for _ in range(epochs):
        model.partial_fit(scaled, y, classes=classes)
    return scaler, model


def probabilities(fitted, x, classes):
    scaler, model = fitted
    if scaler is not None:
        x = np.clip(scaler.transform(x), -6, 6)
    order = [list(model.classes_).index(k) for k in classes]
    return model.predict_proba(x)[:, order]


def train_modes(x, y, profile, seed):
    idx = np.flatnonzero(np.isin(y, MODES))
    if set(y[idx]) != set(MODES):
        raise ValueError("Training fold lacks a gait mode")
    idx = idx[sample(y[idx], 30000, seed)]
    return fit_classifier(x[idx], y[idx], seed, profile == "baseline")


def smooth(p, trial, weight=0.65):
    """One-sided exponential smoothing, reset for every clip."""
    out = p.copy()
    for i in range(1, len(out)):
        if trial[i] == trial[i - 1]:
            out[i] = weight * p[i] + (1 - weight) * out[i - 1]
    return out


def tempered(p, temperature):
    return softmax(np.log(np.maximum(p, 1e-9)) / temperature, axis=1)


def calibrate(fit, x, y, trial):
    """Tune one temperature on a disjoint, training-only validation group."""
    p = smooth(probabilities(fit, x, MODES), trial)
    rows, cols = np.where(y[:, None] == np.array(MODES)[None, :])
    if not len(rows):
        raise ValueError("No steady labels for calibration")
    grid = np.linspace(0.5, 4, 36)
    losses = [-np.mean(np.log(tempered(p, t)[rows, cols] + 1e-12)) for t in grid]
    return float(grid[np.argmin(losses)])


def phase_features(x, trial, offline=False):
    # Distinguish the entry/exit intervals from active gait and the background.
    # Lagged samples are clipped to the beginning of each individual recording.
    edges = np.r_[True, trial[1:] != trial[:-1]]
    rows = np.arange(len(trial))
    start = np.maximum.accumulate(np.where(edges, rows, 0))
    lag = round(0.8 * HZ / HOP)
    earlier = x[np.maximum(start, rows-lag)]
    if offline:
        end = np.minimum.accumulate(np.where(np.r_[edges[1:], True], rows, len(rows))[::-1])[::-1]
        return np.column_stack((x, earlier, x[np.minimum(end, rows+lag)]))
    return np.column_stack((x, earlier))


def fit_pipeline(x, truth, slope, trial, profile, seed, temperature):
    mode_fit = train_modes(x, truth, profile, seed)
    phase = np.where(np.isin(truth, MODES), "ACTIVE", truth)
    chosen = sample(phase, 30000, seed)
    ctx = phase_features(x, trial, profile == "offline")
    detector = fit_classifier(ctx[chosen], phase[chosen], seed, epochs=14)
    ramps = np.flatnonzero(np.isin(truth, ["RA", "RD"]))
    if not np.isfinite(slope[ramps]).all():
        raise ValueError("Invalid ramp targets")
    # The regressor fits ramp magnitudes only. Its sign comes from the predicted mode.
    chosen = np.random.default_rng(seed).choice(ramps, min(len(ramps), 14000), replace=False)
    reg = ExtraTreesRegressor(n_estimators=60, min_samples_leaf=5, max_features=0.25,
                              random_state=seed, n_jobs=3)
    reg.fit(x[chosen], np.abs(slope[chosen]))
    return dict(mode=mode_fit, phase=detector, regressor=reg, profile=profile,
                median=float(np.median(np.abs(slope[ramps]))), temperature=temperature)


def predict(model, x, trial):
    """No labels, recording times, activity or incline needed at inference."""
    p = smooth(probabilities(model["mode"], x, MODES), trial)
    p = tempered(p, model["temperature"])
    mode = np.array(MODES)[p.argmax(axis=1)]
    ctx = phase_features(x, trial, model["profile"] == "offline")
    phases = np.array(["ACTIVE", "TRANS", "OTHER"])
    phase_p = smooth(probabilities(model["phase"], ctx, phases), trial, weight=0.8)
    phase = phases[phase_p.argmax(axis=1)]
    state = np.where(phase == "ACTIVE", mode, phase)
    confidence = p.max(axis=1)
    uncertain = confidence < THRESHOLD
    decision = np.where((phase == "ACTIVE") & uncertain, "UNKNOWN", state)
    magnitude = model["regressor"].predict(x)
    sign = np.select([mode == "RA", mode == "RD", mode == "LW"], [1., -1., 0.], default=np.nan)
    return pd.DataFrame(dict(mode=mode, mode_confidence=confidence, phase=phase,
                             transition_score=phase_p[:, 1], state=state, decision=decision,
                             ramp_magnitude=magnitude, median_baseline=model["median"],
                             slope_deg=np.where(decision == mode, sign * magnitude, np.nan),
                             **{f"p_{k}": p[:, j] for j, k in enumerate(MODES)}))
