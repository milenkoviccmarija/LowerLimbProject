"""Jednaki uzorci, klasifikator i izglađivanje za sve postavke senzora."""

import numpy as np
import pandas as pd

from project_locoD.gait.experiment import dataset, splits

from .nagib import predict_modes
from .zajednicko import LABELS, MODES, SEED, SUBJECTS, save_modes


def load_force(cache, meta, quality):
    lab = cache / "lab"
    audit = pd.concat([pd.read_csv(lab / f"{s}.csv") for s in SUBJECTS], ignore_index=True)
    keys = ["trial", "imu_sha256", "conditions_sha256", "windows"]
    pd.testing.assert_frame_equal(audit[keys], quality[keys])
    if not np.array_equal(np.repeat(audit.trial.to_numpy(), audit.windows), meta.trial):
        raise ValueError("Različite probe platforme i IMU")
    arrays = []
    for s in SUBJECTS:
        with np.load(lab / f"{s}.npz") as data:
            arrays.append(data["force"])
    return np.vstack(arrays), audit


def evaluate(cache, out):
    meta, x, quality = dataset(cache / "imu", SUBJECTS, "full")
    force, audit = load_force(cache, meta, quality)
    audit.to_csv(out / "poreklo.csv", index=False)
    width = x.shape[1] // 3
    y, trial = meta.truth.to_numpy(str), meta.trial.to_numpy()
    frame = meta[LABELS].copy()
    for name, signals in (
        ("butina", x[:, :width]),
        ("potkolenica", x[:, width : 2 * width]),
        ("par", x[:, : 2 * width]),
        ("tri", x),
        ("par_FP", np.column_stack([x[:, : 2 * width], force])),
    ):
        predicted = np.empty(len(y), dtype="<U2")
        for i, (train, test) in enumerate(splits(meta, "loso")):
            predicted[test] = predict_modes(signals, y, trial, train, test, SEED + i)
        frame[name] = predicted
        print("Senzori", name, flush=True)
    frame[LABELS + ["tri"]].to_parquet(cache / "tri_imu.parquet", index=False)
    save_modes(frame[frame.truth.isin(MODES)], out, "senzori")
