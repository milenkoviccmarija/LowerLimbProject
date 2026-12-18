"""Camargo trial IO, quality checks and label-independent IMU windows."""
from __future__ import annotations

from hashlib import sha256
from pathlib import Path, PureWindowsPath
import re

import matio
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfilt, sosfilt_zi

HZ = 200
WIDTH = 240
HOP = 20
SENSORS = ("thigh", "shank", "foot")
MODES = ("LW", "RA", "RD", "SA", "SD")
LABELS = dict(zip(("walk", "rampascent", "rampdescent", "stairascent", "stairdescent"), MODES))
ACTIVITIES = ("levelground", "ramp", "stair")
CUTOFF = 15


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read_imu(path):
    if path.suffix == ".mat":
        frame = matio.load_from_mat(path, add_table_attrs=True)["data"]
    elif path.suffix == ".parquet":
        frame = pd.read_parquet(path)
    elif path.suffix == ".csv":
        frame = pd.read_csv(path)
    else:
        raise ValueError("Expected .mat, .parquet or .csv")
    return frame.rename(columns={"Header": "time_s"})


def channels(sensor):
    return [f"{sensor}_{signal}_{axis}" for signal in ("Accel", "Gyro") for axis in "XYZ"]


def validate(frame, sensors):
    required = ["time_s", *(c for s in sensors for c in channels(s))]
    missing = sorted(set(required) - set(frame.columns))
    if missing or not frame.columns.is_unique:
        raise ValueError(f"Missing or duplicate IMU columns: {missing}")
    if len(frame) < WIDTH:
        raise ValueError(f"At least {WIDTH} samples required")
    if not np.isfinite(frame[required].to_numpy(float)).all():
        raise ValueError("Nonfinite IMU samples")
    time = frame.time_s.to_numpy(float)
    if not np.allclose(np.diff(time), 1 / HZ, rtol=0.02, atol=1e-7):
        raise ValueError("Expected regular increasing 200 Hz timestamps without gaps")
    for sensor in sensors:
        values = frame[channels(sensor)].to_numpy(float)
        if np.ptp(values, axis=0).max() < 1e-8:
            raise ValueError(f"Constant sensor: {sensor}")
    return time


def gravity_features(w):
    """Prefer samples with low rotation and near-unit acceleration magnitude.

    All estimates are local. The optional tilt offset uses only the first
    complete window of the same trial, already available for every decision.
    """
    penalty = w[:, 7] ** 2 + (6 * (w[:, 6] - 1)) ** 2
    weights = 1 / (0.02 + penalty)
    gravity = np.einsum("nt,nct->nc", weights, w[:, :3]) / weights.sum(axis=1, keepdims=True)
    scale = np.maximum(np.linalg.norm(gravity, axis=1, keepdims=True), 1e-7)
    unit = gravity / scale
    tilt = np.degrees(np.arcsin(np.clip(unit[:, 0], -1, 1)))
    change = unit - unit[:1]
    return np.column_stack([gravity, tilt, change, tilt - tilt[0],
                            np.linalg.norm(change, axis=1), weights.mean(axis=1)])


def windows(frame, sensors):
    """Causal low-pass. A row uses samples only through its right edge, including it."""
    time = validate(frame, sensors)
    end = np.arange(WIDTH - 1, len(frame), HOP)
    sos = butter(2, CUTOFF, fs=HZ, output="sos")
    features = {}
    for sensor in sensors:
        x = frame[channels(sensor)].to_numpy(float)
        clean, _ = sosfilt(sos, x, axis=0, zi=sosfilt_zi(sos)[:, :, None] * x[0])
        norms = np.linalg.norm(clean.reshape(-1, 2, 3), axis=2)
        signals = np.column_stack((clean, norms))
        w = np.lib.stride_tricks.sliding_window_view(signals, WIDTH, axis=0)[::HOP]
        mean = w.mean(axis=2)
        std = w.std(axis=2)
        basic = [mean, std, w.min(axis=2), w.max(axis=2)]
        # Phase-independent shape, cross-channel correlations and short-term changes.
        centered = w - mean[:, :, None]
        z = centered / np.maximum(std[:, :, None], 1e-5)
        corr = (z @ z.transpose(0, 2, 1)) / WIDTH
        rows, cols = np.triu_indices(8, 1)
        short = w[:, :, -80:]
        spectral = np.abs(np.fft.rfft(centered[:, :, ::4], axis=-1)) / (WIDTH // 4)
        angular_excursion = np.ptp(np.cumsum(centered[:, 3:6, :], axis=-1), axis=-1) / HZ
        extra = [np.diff(w, axis=2).std(axis=2), corr[:, rows, cols],
                 spectral[:, :, 1:5].reshape(len(w), -1), angular_excursion,
                 short.mean(axis=2), short.std(axis=2), gravity_features(w)]
        features[sensor] = np.column_stack(basic + extra).astype("float32")
    return time, end, features


def mode(label):
    if label in LABELS:
        return LABELS[label]
    if label in {"idle", "stand", "turn", "turn1", "turn2"}:
        return "OTHER"
    if "-" in label and all(x in {*LABELS, "stand"} for x in label.split("-")):
        return "TRANS"
    raise ValueError(f"Unrecognized label {label!r}")


def scalar(value):
    return np.asarray(value).item()


def reference(path, time):
    info = matio.load_from_mat(path, add_table_attrs=True)
    table = info["labels"]
    if len(time) != len(table) or not np.allclose(time, table["Header"], rtol=0, atol=1e-5):
        raise ValueError("Label and IMU timestamps differ")
    if np.any(info.get("labelError", 0)):
        raise ValueError("Dataset labelError flag")
    labels = table.Label.map(lambda x: str(scalar(x))).to_numpy(str)
    unique, index = np.unique(labels, return_inverse=True)
    states = np.array([mode(x) for x in unique])[index]
    incline = float(scalar(info.get("rampIncline", np.nan)))
    if np.isin(states, ["RA", "RD"]).any() and not 0 < incline < 90:
        raise ValueError("Missing/invalid rampIncline")
    slope = np.select([states == "LW", states == "RA", states == "RD"],
                      [0., incline, -incline], default=np.nan)
    source = PureWindowsPath(str(scalar(info["file"]))).stem
    if not source:
        raise ValueError("Missing source recording identifier")
    return source, labels, states, slope


def discover(roots):
    subjects = {}
    for root in roots:
        if not root.is_dir():
            raise ValueError(f"Data directory not found: {root}")
        paths = [root] if re.fullmatch(r"AB[0-9]+", root.name) else sorted(root.glob("AB[0-9][0-9]"))
        for sub in paths:
            if not sub.is_dir():
                continue
            if sub.name in subjects:
                raise ValueError(f"Duplicate subject {sub.name}")
            subjects[sub.name] = sub
    if not subjects:
        raise ValueError("No Camargo subject directories")
    return subjects


def build_subject(sub, root, sensors):
    parts, arrays, audit = [], {s: [] for s in sensors}, []
    for activity in ACTIVITIES:
        paths = {p.parent.parent / "imu" / p.name
                 for folder in ("imu", "conditions")
                 for p in root.glob(f"*/{activity}/{folder}/*.mat") if not p.name.startswith(".")}
        if not paths:
            raise ValueError(f"{sub}: missing {activity}")
        for path in sorted(paths):
            session = path.parents[2].name
            base = f"{sub}/{session}/{activity}/"
            trial = base + path.stem
            cond = path.parent.parent / "conditions" / path.name
            row = dict(subject=sub, trial=trial, activity=activity, status="ok")
            audit.append(row)
            try:
                row.update(imu_sha256=digest(path), conditions_sha256=digest(cond))
                time, ends, features = windows(read_imu(path), sensors)
                source, labels, states, slope = reference(cond, time)
            except (ValueError, KeyError, OSError, TypeError) as error:
                row.update(status="excluded", reason=str(error))
                continue
            group = base + source
            row.update(recording=group, samples=len(time), duration_s=time[-1]-time[0],
                       windows=len(ends), fs_hz=1/np.median(np.diff(time)))
            centers = ends - WIDTH // 2
            meta = pd.DataFrame(dict(subject=sub, trial=trial, recording=group, activity=activity,
                                     time_s=time[ends], label=labels[ends], truth=states[ends],
                                     slope_true=slope[ends], center_time=time[centers],
                                     center_truth=states[centers], center_slope=slope[centers]))
            parts.append(meta)
            for s in sensors:
                arrays[s].append(features[s])
    if not parts:
        raise ValueError(f"No valid recordings for {sub}: {audit[:2]}")
    return pd.concat(parts, ignore_index=True), {k: np.vstack(v) for k, v in arrays.items()}, pd.DataFrame(audit)


def prepare(roots, cache, sensors=SENSORS):
    cache.mkdir(parents=True, exist_ok=True)
    for sub, path in sorted(discover(roots).items()):
        print("Reading", sub, flush=True)
        meta, data, audit = build_subject(sub, path, sensors)
        audit.to_csv(cache / f"{sub}_quality.csv", index=False)
        meta.to_parquet(cache / f"{sub}.parquet", index=False)
        np.savez(cache / f"{sub}.npz", **data)
        print(sub, len(meta), "windows", audit.status.value_counts().to_dict(), flush=True)
