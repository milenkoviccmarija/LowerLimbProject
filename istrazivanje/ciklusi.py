"""Kauzalni detektori HS i TO za obe noge, evaluacija i normalizacija završenih ciklusa."""

import numpy as np
import pandas as pd

from project_locoD.gait.data import HZ
from project_locoD.gait.metrics import match_events
from project_locoD.gait.model import fit_classifier, probabilities

from .laboratorija import EVENTS, LAGS, SIDES, STEP
from .zajednicko import SEED, SUBJECTS

DT = STEP / HZ
TOL = 0.15
CLASSES = ("none", *EVENTS)
GRID = np.arange(101)


def history(signals, starts, ids):
    rows = np.maximum(starts[ids, None], ids[:, None] - LAGS)
    return signals[rows].reshape(len(ids), -1)


def targets(size, events):
    """Pozitivan interval [događaj, događaj + 80 ms). Nema pomeranja unazad."""
    y = np.zeros(size, dtype=np.int8)
    for k, key in enumerate(EVENTS, 1):
        for sample in events.get(key, []):
            start = (sample + STEP - 1) // STEP
            y[start : start + 4] = k
    return y


def crossings(scores, cutoff=0.5):
    result = {}
    for k, key in enumerate(EVENTS, 1):
        high = scores[:, k] >= cutoff
        hits = []
        for i in np.flatnonzero(high & ~np.r_[False, high[:-1]]):
            if not hits or i - hits[-1] >= 16:
                hits.append(i)
        result[key] = np.array(hits, dtype=int)
    return result


def cycles(signals, detected):
    """Samo dva susedna kontakta iste noge između kojih je jedno odizanje."""
    for start, end in zip(detected["HeelStrike"], detected["HeelStrike"][1:]):
        toes = detected["ToeOff"]
        valid = toes[(toes > start) & (toes < end)]
        if len(valid) != 1 or not 0.4 <= (end - start) * DT <= 2.5:
            continue
        indices = np.arange(start, end + 1)
        grid = np.linspace(start, end, len(GRID))
        normalized = np.stack([np.interp(grid, indices, signals[start : end + 1, k]) for k in (1, 3, 5)])
        yield start, valid[0], end, normalized


def read_lab(lab):
    refs, arrays, tables = {}, [], []
    for sub in SUBJECTS:
        with np.load(lab / f"{sub}.npz") as data:
            arrays.append(data["signals"])
        info = pd.read_csv(lab / f"{sub}.csv")
        if info.samples.sum() != len(arrays[-1]):
            raise ValueError("Neusaglašeni ciklusi " + sub)
        tables.append(info)
        events = pd.read_csv(lab / f"{sub}_events.csv")
        for (trial, side, key), g in events.groupby(["trial", "side", "event"]):
            refs.setdefault((trial, side), {})[key] = g["sample"].to_numpy()
    meta = pd.concat(tables, ignore_index=True)
    meta["offset"] = meta.samples.cumsum() - meta.samples
    return meta, np.vstack(arrays), refs


def train_ids(y, mask, seed):
    rng = np.random.default_rng(seed)
    chosen = []
    for k, n in enumerate((30000, 10000, 10000)):
        candidates = np.flatnonzero(mask & (y == k))
        if not len(candidates):
            raise ValueError("Nedostaje klasa za detekciju ciklusa")
        chosen.append(rng.choice(candidates, min(n, len(candidates)), replace=False))
    return rng.permutation(np.concatenate(chosen))


def evaluate(cache, out):
    meta, signals, refs = read_lab(cache / "lab")
    starts = np.repeat(meta.offset.to_numpy(), meta.samples)
    people = np.repeat(meta.subject.to_numpy(), meta.samples)
    counts, events, segments, normalized = [], [], [], []
    for side in SIDES:
        y = np.concatenate([targets(r.samples, refs.get((r.trial, side), {})) for r in meta.itertuples()])
        for i, person in enumerate(SUBJECTS):
            ids = train_ids(y, people != person, SEED + i)
            fit = fit_classifier(
                history(signals, starts, ids), np.array(CLASSES)[y[ids]], SEED + i, epochs=16
            )
            test = np.flatnonzero(people == person)
            scores = probabilities(fit, history(signals, starts, test), CLASSES)
            errors = {key: [] for key in EVENTS}
            totals = {key: [0, 0] for key in EVENTS}
            for r in meta[meta.subject == person].itertuples():
                begin = r.offset - test[0]
                det = crossings(scores[begin : begin + r.samples])
                actual = refs.get((r.trial, side), {})
                for key in EVENTS:
                    ref = np.array(actual.get(key, [])) / HZ
                    pred = det[key] * DT
                    totals[key][0] += len(ref)
                    totals[key][1] += len(pred)
                    errors[key].extend(match_events(ref, pred, TOL))
                    events.extend((r.trial, side, key, r.start_s + t) for t in pred)
                clip = signals[r.offset : r.offset + r.samples]
                for a, b, c, curve in cycles(clip, det):
                    segments.append(
                        (
                            r.trial,
                            side,
                            r.start_s + a * DT,
                            r.start_s + b * DT,
                            r.start_s + c * DT,
                            (c - a) * DT,
                            (b - a) * 100 / (c - a),
                        )
                    )
                    normalized.append(curve.astype("float32"))
            for key, (n, m) in totals.items():
                e = errors[key]
                counts.append(
                    {
                        "subject": person,
                        "side": side,
                        "event": key,
                        "reference": n,
                        "detected": m,
                        "matched": len(e),
                        "precision": len(e) / max(m, 1),
                        "recall": len(e) / max(n, 1),
                        "f1": 2 * len(e) / max(n + m, 1),
                        "median_delay_ms": np.median(e) * 1000 if e else np.nan,
                        "mae_ms": np.mean(np.abs(e)) * 1000 if e else np.nan,
                    }
                )
            print("Ciklusi", side, person, len(segments), flush=True)
    result = pd.DataFrame(counts)
    result.to_csv(out / "dogadjaji_osobe.csv", index=False)
    summary = result.groupby(["side", "event"]).agg(
        reference=("reference", "sum"),
        detected=("detected", "sum"),
        matched=("matched", "sum"),
        precision=("precision", "mean"),
        recall=("recall", "mean"),
        f1=("f1", "mean"),
        mae_ms=("mae_ms", "mean"),
    )
    summary.to_csv(out / "dogadjaji.csv")
    print(summary.to_string(), flush=True)
    pd.DataFrame(events, columns=["trial", "side", "event", "time_s"]).to_parquet(
        out / "detekcije.parquet", index=False
    )
    index = pd.DataFrame(
        segments, columns=["trial", "side", "hs_s", "to_s", "next_hs_s", "duration_s", "to_pct"]
    )
    index.to_parquet(out / "ciklusi.parquet", index=False)
    index.groupby(["trial", "side"]).head(1).groupby("side").head(4).to_csv(
        out / "primer_ciklusa.csv", index=False
    )
    curves = np.stack(normalized)
    np.savez_compressed(out / "ciklusi.npz", grid=GRID, gyro=curves)
    averages = []
    for (person, side), g in index.groupby([index.trial.str.split("/").str[0], "side"]):
        avg = curves[g.index].mean(axis=0)
        averages.append(
            pd.DataFrame(
                {
                    "subject": person,
                    "side": side,
                    "n": len(g),
                    "phase_pct": GRID,
                    "thigh": avg[0],
                    "shank": avg[1],
                    "foot": avg[2],
                }
            )
        )
    pd.concat(averages).to_csv(out / "faze.csv", index=False)
