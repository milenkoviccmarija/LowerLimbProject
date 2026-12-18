"""Metrics computed exclusively on out-of-fold predictions."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score

from .data import HOP, HZ, MODES
from .model import THRESHOLD, SEED

STATES = (*MODES, "TRANS", "OTHER")
TOLERANCE = 0.5


def segments(time, state):
    """End times are exclusive. A segment spans one or more prediction steps."""
    values = np.asarray(state)
    time = np.asarray(time)
    starts = np.flatnonzero(np.r_[True, values[1:] != values[:-1]])
    ends = np.r_[starts[1:], len(time)]
    return pd.DataFrame(dict(start_s=time[starts], end_s=time[ends-1] + HOP / HZ,
                             state=values[starts], windows=ends - starts))


def onsets(time, state):
    # Left-censored intervals cannot establish an onset.
    active = np.asarray(state) == "TRANS"
    return np.asarray(time)[1:][active[1:] & ~active[:-1]]


def confirmed_onsets(time, state, persistence=3):
    """Report on confirmation, without using future data or backdating."""
    mask = np.asarray(state) == "TRANS"
    active = mask[0]
    count = 0
    result = []
    for t, value in zip(np.asarray(time)[1:], mask[1:]):
        count = count + 1 if value != active else 0
        if count >= persistence:
            active = value
            count = 0
            if active:
                result.append(t)
    return np.asarray(result)


def match_events(reference, predicted, tolerance=TOLERANCE):
    """One-to-one ordered pairing of onsets within the time tolerance."""
    i = j = 0
    delta = []
    while i < len(reference) and j < len(predicted):
        diff = predicted[j] - reference[i]
        if abs(diff) <= tolerance + 1e-8:
            delta.append(diff)
            i += 1
            j += 1
        elif diff < 0:
            j += 1
        else:
            i += 1
    return delta


def transition_metrics(frame):
    actual = estimated = raw_count = raw_hits = 0
    errors = []
    for _, g in frame.groupby("trial", sort=False):
        ref = onsets(g.time_s, g.truth)
        raw = onsets(g.time_s, g.state)
        raw_count += len(raw)
        raw_hits += len(match_events(ref, raw))
        pred = confirmed_onsets(g.time_s, g.state)
        actual += len(ref)
        estimated += len(pred)
        errors.extend(match_events(ref, pred))
    matches = len(errors)
    return dict(raw_event_f1=2 * raw_hits / max(1, actual + raw_count),
                raw_false_per_min=(raw_count - raw_hits) * 60 * HZ / (len(frame) * HOP),
                n_events=actual, detected_events=estimated, matched_events=matches,
                event_precision=matches / max(1, estimated), event_recall=matches / max(1, actual),
                event_f1=2 * matches / max(1, actual + estimated),
                false_per_min=(estimated - matches) * 60 * HZ / (len(frame) * HOP),
                median_delay_s=np.median(errors) if errors else np.nan,
                mean_absolute_delay_s=np.mean(np.abs(errors)) if errors else np.nan)


def mode_metrics(frame):
    steady = frame[frame.truth.isin(MODES)]
    y = steady.truth
    pred = steady["mode"]
    return dict(n_steady=len(y), accuracy=accuracy_score(y, pred),
                balanced_accuracy=balanced_accuracy_score(y, pred),
                macro_f1=f1_score(y, pred, labels=MODES, average="macro", zero_division=0),
                lw_rd=int(((y == "LW") & (pred == "RD") | (y == "RD") & (pred == "LW")).sum()),
                ra_sa=int(((y == "RA") & (pred == "SA") | (y == "SA") & (pred == "RA")).sum()))


def reliability(frame):
    g = frame[frame.truth.isin(MODES)]
    r = pd.DataFrame({"confidence": g.mode_confidence, "correct": g["mode"] == g.truth})
    return r.groupby(pd.cut(r.confidence, bins=np.linspace(0, 1, 11), include_lowest=True),
                     observed=True).agg(n=("correct", "size"), accuracy=("correct", "mean"),
                                        mean_score=("confidence", "mean")).reset_index(drop=True)


def system_metrics(frame):
    steady = frame[frame.truth.isin(MODES)]
    accepted = steady[steady.mode_confidence >= THRESHOLD]
    ramps = frame[frame.truth.isin(["RA", "RD"])]
    err = ramps.ramp_magnitude - ramps.slope_true.abs()
    emitted = ramps[ramps.decision.isin(["RA", "RD"])]
    bins = reliability(frame)
    ece = (bins.n * (bins.mean_score - bins.accuracy).abs()).sum() / bins.n.sum()
    return dict(n_total=len(frame), state_accuracy=(frame.truth == frame.state).mean(),
                state_f1=f1_score(frame.truth, frame.state, labels=STATES, average="macro", zero_division=0),
                decision_accuracy=(frame.truth == frame.decision).mean(),
                unknown_rate=(frame.decision == "UNKNOWN").mean(),
                transition_window_f1=f1_score(frame.truth == "TRANS", frame.state == "TRANS", zero_division=0),
                ece=ece, coverage=len(accepted) / len(steady),
                selective_accuracy=(accepted.truth == accepted["mode"]).mean(),
                n_ramp=len(ramps), mae_deg=err.abs().mean(), rmse_deg=np.sqrt((err**2).mean()),
                median_mae_deg=(ramps.median_baseline - ramps.slope_true.abs()).abs().mean(),
                ramp_coverage=len(emitted) / len(ramps),
                signed_mae_deg=(emitted.slope_true - emitted.slope_deg).abs().mean(),
                **transition_metrics(frame))


def confusion(frame, state=False):
    labels = STATES if state else MODES
    valid = frame[frame.truth.isin(labels)]
    counts = confusion_matrix(valid.truth, valid["state" if state else "mode"], labels=labels)
    return pd.DataFrame(counts, index=pd.Index(labels, name="truth"), columns=labels)


def summarize(out, config):
    rows, by_fold, slopes, reliability_rows = [], [], [], []
    for profile in config["profiles"] + (["history"] if config.get("history") else []):
        frame = pd.read_parquet(out / f"predictions_{profile}.parquet")
        systems = "state" in frame

        def score(part):
            return dict(profile=profile, **mode_metrics(part), **(system_metrics(part) if systems else {}))

        rows.append(score(frame))
        for name, part in frame.groupby("fold"):
            by_fold.append(dict(fold=name, **score(part)))
        confusion(frame).to_csv(out / f"confusion_{profile}.csv")
        if systems:
            confusion(frame, state=True).to_csv(out / f"states_{profile}.csv")
            reliability_rows.append(reliability(frame).assign(profile=profile))
            for angle, part in frame[frame.truth.isin(["RA", "RD"])].groupby("slope_true"):
                err = part.ramp_magnitude - abs(angle)
                slopes.append(dict(profile=profile, slope_deg=angle, n=len(part),
                                   mean_magnitude=part.ramp_magnitude.mean(),
                                   mae_deg=err.abs().mean(), bias_deg=err.mean(),
                                   rmse_deg=np.sqrt((err**2).mean())))
    overall = pd.DataFrame(rows).set_index("profile")
    folds = pd.DataFrame(by_fold)
    folds.to_csv(out / "by_fold.csv", index=False)
    overall.to_csv(out / "pooled.csv")
    pd.DataFrame(slopes).to_csv(out / "by_slope.csv", index=False)
    pd.concat(reliability_rows).to_csv(out / "reliability.csv", index=False)
    averages = folds.drop(columns="fold").groupby("profile", sort=False).mean()
    averages.to_csv(out / "mean_fold.csv")
    if config["protocol"] == "loso":
        n = len(config["subjects"])
        ids = np.random.default_rng(SEED).integers(n, size=(5000, n))
        ci = []
        for field in ["accuracy", "macro_f1", "state_accuracy", "mae_deg", "event_f1"]:
            wide = folds.pivot(index="fold", columns="profile", values=field).dropna(axis=1)
            if "thigh" in wide:
                wide["full_minus_thigh"] = wide["full"] - wide["thigh"]
            for key in wide:
                values = wide[key].to_numpy()
                low, high = np.quantile(values[ids].mean(axis=1), [0.025, 0.975])
                ci.append(dict(metric=field, profile=key, mean=values.mean(), low=low, high=high))
        pd.DataFrame(ci).to_csv(out / "subject_intervals.csv", index=False)
    return overall, folds, averages
