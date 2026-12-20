"""Usklađivanje platformi na 1 kHz, IMU i referentnih ciklusa na 200 Hz."""

import matio
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfilt, sosfilt_zi

from project_locoD.gait.data import (
    HOP,
    HZ,
    SENSORS,
    WIDTH,
    channels,
    digest,
    read_imu,
    validate,
)

from .zajednicko import SUBJECTS, TRAIN

SIDES = ("gcRight", "gcLeft")
EVENTS = ("HeelStrike", "ToeOff")
STEP = 4  # odluka na 20 ms
LAGS = np.array([0, 1, 2, 3, 4, 6, 8, 11, 15, 20, 25, 30, 35, 40])


def sync(t, expected):
    if len(t) != len(expected) or not np.allclose(t, expected, atol=1e-5, rtol=0):
        raise ValueError("Nepoklopljene vremenske ose")


def force_windows(fp, time):
    t = fp.Header.to_numpy(float)
    if not len(t) or not np.allclose(np.diff(t), 0.001, atol=1e-6):
        raise ValueError("Neočekivana frekvencija platforme")
    # Poneki snimak počinje 1 ms kasnije ili završava 1 ms ranije.
    left, right = np.rint([(t[0] - time[0]) * 1000, (time[-1] - t[-1]) * 1000]).astype(int)
    if left not in (0, 1) or right not in (0, 1):
        raise ValueError("Nepoklopljene granice snimaka")
    sync(t, time[0] + (np.arange(len(t)) + left) / 1000)
    sync(time, time[0] + np.arange(len(time)) / HZ)
    if len(t) + left + right != 5 * (len(time) - 1) + 1:
        raise ValueError("Nedostaju podaci platforme")
    y = fp.filter(regex=r"^FP[0-9]+_vy$").to_numpy(float)
    if not y.shape[1] or not np.isfinite(y).all():
        raise ValueError("Nedostaju vertikalne sile")
    # Zbir svih ploča bez identiteta, koordinata i broja platformi.
    total = np.pad(y.sum(axis=1), (left, right), constant_values=np.nan)
    indices = np.arange(WIDTH - 1, len(time), HOP) * 5
    windows = np.lib.stride_tricks.sliding_window_view(total, (WIDTH - 1) * 5 + 1)
    w = windows[indices - (WIDTH - 1) * 5]
    return np.column_stack(
        [
            np.nanmax(w, 1),
            np.nanmean(w, 1),
            np.nanstd(w, 1),
            (w > 20).sum(1) / np.isfinite(w).sum(1),
            np.nanmean(w[:, -200:], 1),
            np.nanmax(w[:, -200:], 1),
        ]
    ).astype("float32")


def imu_signals(frame):
    cols = [col for sensor in SENSORS for col in channels(sensor)]
    raw = frame[cols].to_numpy(float)
    sos = butter(2, 18, fs=HZ, output="sos")
    signal, _ = sosfilt(sos, raw, axis=0, zi=sosfilt_zi(sos)[:, :, None] * raw[0])
    # Norme ne zavise od orijentacije osa. Zadržavamo i smer rotacije stopala.
    magnitude = np.linalg.norm(signal.reshape(len(raw), 6, 3), axis=2)
    return np.column_stack([magnitude, signal[:, -3:]])[::STEP].astype("float32")


def reference_events(gc, time):
    sync(gc.Header.to_numpy(), time)
    values = gc[list(EVENTS)].to_numpy(float)
    if not np.isfinite(values).all() or values.min() < -1e-4 or values.max() > 100.0001:
        raise ValueError("Neispravan procenat ciklusa")
    return [np.flatnonzero(np.diff(col) < -50) + 1 for col in values.T]


def prepare_lab(cache, subjects=SUBJECTS):
    lab = cache / "lab"
    lab.mkdir(exist_ok=True, parents=True)
    for sub in subjects:
        quality = pd.read_csv(cache / "imu" / f"{sub}_quality.csv")
        signals, force, events, audit = [], [], [], []
        for row in quality.itertuples():
            base = TRAIN / row.trial
            files = {k: base.parent / k / (base.name + ".mat") for k in ("imu", "fp", *SIDES)}
            if digest(files["imu"]) != row.imu_sha256:
                raise ValueError(f"Promenjen IMU snimak {base}")
            frame = read_imu(files["imu"])
            time = validate(frame, SENSORS)
            sig = imu_signals(frame)
            signals.append(sig)
            entry = {
                "subject": sub,
                "trial": row.trial,
                "start_s": time[0],
                "samples": len(sig),
                "windows": row.windows,
                "imu_sha256": row.imu_sha256,
                "conditions_sha256": row.conditions_sha256,
            }
            for key in ("fp", *SIDES):
                path = files[key]
                entry[key + "_sha256"] = digest(path)
                table = matio.load_from_mat(path, add_table_attrs=True)["data"]
                if key == "fp":
                    entry["fp_start_ms"] = round((table.Header.iloc[0] - time[0]) * 1000)
                    entry["fp_end_ms"] = round((table.Header.iloc[-1] - time[-1]) * 1000)
                    x = force_windows(table, time)
                    if len(x) != row.windows:
                        raise ValueError(f"Broj prozora {path}")
                    force.append(x)
                else:
                    for event, samples in zip(EVENTS, reference_events(table, time)):
                        events.extend((row.trial, key, event, i) for i in samples)
            audit.append(entry)
        pd.DataFrame(audit).to_csv(lab / f"{sub}.csv", index=False)
        pd.DataFrame(events, columns=["trial", "side", "event", "sample"]).to_csv(
            lab / f"{sub}_events.csv", index=False
        )
        np.savez(lab / f"{sub}.npz", signals=np.vstack(signals), force=np.vstack(force))
        print("FP i ciklusi", sub, len(audit), len(events), flush=True)
