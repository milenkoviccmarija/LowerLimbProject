"""Detekcija okreta i ciklusa na novom IMU snimku bez oznaka ili platforme."""

from importlib.metadata import version

import joblib
import numpy as np
import pandas as pd

from project_locoD.gait.context import fit_history, history
from project_locoD.gait.experiment import dataset
from project_locoD.gait.model import THRESHOLD, fit_classifier, probabilities

from . import ciklusi
from .laboratorija import SIDES, imu_signals
from .prelazi import PHASES, detect, expand_turn
from .zajednicko import SEED, SUBJECTS


def train(cache, out):
    meta, x, _ = dataset(cache / "imu", SUBJECTS, "full")
    labels = pd.concat(
        [pd.read_parquet(cache / "imu" / f"{s}.parquet", columns=["label"]) for s in SUBJECTS],
        ignore_index=True,
    ).label
    ctx = history(x, meta.trial.to_numpy())
    turn = fit_history(ctx, expand_turn(meta.truth, labels), SEED)
    del ctx, x
    models = {"turn": turn, "subjects": SUBJECTS, "sklearn": version("scikit-learn")}
    trials, signals, refs = ciklusi.read_lab(cache / "lab")
    starts = np.repeat(trials.offset.to_numpy(), trials.samples)
    for side in SIDES:
        y = np.concatenate(
            [ciklusi.targets(r.samples, refs.get((r.trial, side), {})) for r in trials.itertuples()]
        )
        ids = ciklusi.train_ids(y, np.ones(len(y), bool), SEED)
        features = ciklusi.history(signals, starts, ids)
        models[side] = fit_classifier(features, np.array(ciklusi.CLASSES)[y[ids]], SEED, epochs=16)
    (out / "modeli").mkdir(exist_ok=True)
    joblib.dump(models, out / "modeli" / "dogadjaji.joblib", compress=3)


def apply(models, frame, x, pred, out):
    if models["sklearn"] != version("scikit-learn"):
        raise ValueError("Neusaglašena verzija scikit-learn")
    trial = np.zeros(len(x), int)
    state, scores = detect(models["turn"], history(x, trial), trial, pred["mode"].to_numpy())
    pred = pred.copy()
    pred["phase"] = np.array(PHASES)[scores.argmax(1)]
    pred["transition_score"] = scores[:, 1]
    pred["turn_score"] = scores[:, 3]
    pred["state"] = state
    pred["decision"] = np.where(
        (pred.phase == "ACTIVE") & (pred.mode_confidence < THRESHOLD), "UNKNOWN", state
    )
    pred["slope_deg"] = np.select(
        [pred.decision == "RA", pred.decision == "RD", pred.decision == "LW"],
        [pred.ramp_magnitude, -pred.ramp_magnitude, 0.0],
        default=np.nan,
    )
    signals = imu_signals(frame)
    features = ciklusi.history(signals, np.zeros(len(signals), int), np.arange(len(signals)))
    events, cycles, curves = [], [], []
    t0 = frame.time_s.iloc[0]
    for side in SIDES:
        probs = probabilities(models[side], features, ciklusi.CLASSES)
        hits = ciklusi.crossings(probs)
        for key, ids in hits.items():
            events.extend((side, key, t0 + i * ciklusi.DT) for i in ids)
        for a, b, c, signal in ciklusi.cycles(signals, hits):
            curves.extend((len(cycles), i, *values) for i, values in enumerate(signal.T))
            cycles.append(
                (side, t0 + a * ciklusi.DT, t0 + b * ciklusi.DT, t0 + c * ciklusi.DT, (b - a) * 100 / (c - a))
            )
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(events, columns=["side", "event", "time_s"]).sort_values("time_s").to_csv(
        out / "dogadjaji.csv", index=False, float_format="%.4f"
    )
    pd.DataFrame(cycles, columns=["side", "hs_s", "to_s", "next_hs_s", "to_pct"]).to_csv(
        out / "ciklusi.csv", index_label="cycle", float_format="%.4f"
    )
    pd.DataFrame(curves, columns=["cycle", "phase_pct", "thigh", "shank", "foot"]).to_csv(
        out / "faze.csv", index=False, float_format="%.6f"
    )
    return pred
