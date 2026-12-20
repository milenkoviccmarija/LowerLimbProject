"""Odvojena klasa TURN i vremenska analiza po probama, aktivnostima i tipu prelaza."""

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score

from project_locoD.gait.context import fit_history, history
from project_locoD.gait.data import HOP, HZ
from project_locoD.gait.experiment import dataset, splits
from project_locoD.gait.metrics import TOLERANCE, confirmed_onsets, transition_metrics
from project_locoD.gait.model import probabilities, smooth

from .zajednicko import LABELS, MODES, SEED, SUBJECTS

STATES = (*MODES, "TRANS", "OTHER", "TURN")
PHASES = ["ACTIVE", "TRANS", "OTHER", "TURN"]


def expand_turn(truth, labels):
    return np.where(np.isin(labels, ["turn", "turn1", "turn2"]), "TURN", truth)


def detect(fitted, ctx, trials, modes, turn=True):
    classes = PHASES if turn else PHASES[:-1]
    scores = smooth(probabilities(fitted, ctx, classes), trials, weight=0.8)
    phase = np.array(classes)[scores.argmax(1)]
    return np.where(phase == "ACTIVE", modes, phase), scores


def pair_times(truth, predictions):
    """Jedan stvarni početak upariti sa najviše jednom potvrdom, u redosledu vremena."""
    i = j = 0
    while i < len(truth) and j < len(predictions):
        delta = predictions[j] - truth[i]
        if abs(delta) <= TOLERANCE + 1e-8:
            yield i, delta
            i += 1
            j += 1
        elif delta < 0:
            j += 1
        else:
            i += 1


def neighborhoods(g):
    """Oko svakog vidljivog početka, uvek unutar iste probe."""
    time = g.time_s.to_numpy()
    actual = g.truth.to_numpy()
    mask = actual == "TRANS"
    starts = np.flatnonzero(mask[1:] & ~mask[:-1]) + 1
    ends = np.flatnonzero(~mask[1:] & mask[:-1]) + 1
    detected = confirmed_onsets(time, g.state)
    matched = dict(pair_times(time[starts], detected))
    correct = g.state.to_numpy() == actual
    events, context = [], []
    for i, start in enumerate(starts):
        later = ends[ends > start]
        kind = g.label.iloc[start]
        events.append({"kind": kind, "delay_s": matched.get(i, np.nan)})
        for n in (5, 10):
            for span, begin in [
                ("pre_pocetka", start - n),
                ("od_pocetka", start),
                ("posle_kraja", later[0] if len(later) else len(time)),
            ]:
                if begin >= 0 and begin + n <= len(time):
                    context.append(
                        {
                            "kind": kind,
                            "span": span,
                            "seconds": n * HOP / HZ,
                            "accuracy": correct[begin : begin + n].mean(),
                        }
                    )
    return events, context


def summarize(frame, out):
    events, contexts, activities, metrics = [], [], [], []
    for person, group in frame.groupby("subject"):
        for name, col in [("polazni", "previous"), ("TURN", "state")]:
            data = group[["trial", "truth", "time_s"]].assign(state=group[col])
            truth = group.truth.replace({"TURN": "OTHER"}) if name == "polazni" else group.truth
            metrics.append(
                dict(
                    subject=person,
                    detector=name,
                    accuracy=(truth == group[col]).mean(),
                    turn_f1=f1_score(truth == "TURN", group[col] == "TURN", zero_division=0)
                    if name == "TURN"
                    else np.nan,
                    **transition_metrics(data),
                )
            )
    for (subject, activity), g in frame.groupby(["subject", "activity"]):
        for name, col in [("polazni", "previous"), ("TURN", "state")]:
            data = g[["trial", "truth", "time_s"]].assign(state=g[col])
            m = transition_metrics(data)
            activities.append(
                {
                    "subject": subject,
                    "activity": activity,
                    "detector": name,
                    "false_count": m["detected_events"] - m["matched_events"],
                    "minutes": len(g) * HOP / HZ / 60,
                    "false_per_min": m["false_per_min"],
                }
            )
    for _, g in frame.groupby("trial", sort=False):
        ev, ctx = neighborhoods(g)
        events.extend(ev)
        contexts.extend(ctx)
    by_type = (
        pd.DataFrame(events)
        .groupby("kind")
        .agg(
            reference=("delay_s", "size"),
            matched=("delay_s", "count"),
            median_delay_s=("delay_s", "median"),
            mean_delay_s=("delay_s", "mean"),
            mae_s=("delay_s", lambda v: v.abs().mean()),
        )
    )
    by_type.to_csv(out / "prelazi_tip.csv")
    details = pd.DataFrame(contexts)
    for prefix, cols in [("okolina", ["span", "seconds"]), ("okolina_tip", ["kind", "span", "seconds"])]:
        details.groupby(cols).accuracy.agg(["size", "mean"]).to_csv(out / f"{prefix}.csv")
    counts = pd.DataFrame(activities)
    counts.to_csv(out / "lazni_osobe.csv", index=False)
    counts.groupby(["detector", "activity"]).agg(
        false_count=("false_count", "sum"),
        minutes=("minutes", "sum"),
        false_per_min=("false_per_min", "mean"),
    ).to_csv(out / "lazni.csv")
    stats = pd.DataFrame(metrics)
    stats.to_csv(out / "prelazi_osobe.csv", index=False)
    avg = stats.drop(columns="subject").groupby("detector").mean()
    avg.to_csv(out / "prelazi.csv")
    mat = confusion_matrix(frame.truth, frame.state, labels=STATES)
    pd.DataFrame(mat, index=STATES, columns=STATES).to_csv(out / "stanja.csv", index_label="truth")
    print(avg[["accuracy", "turn_f1", "event_f1", "false_per_min"]].to_string(), flush=True)


def evaluate(cache, out):
    meta, x, _ = dataset(cache / "imu", SUBJECTS, "full")
    modes = pd.read_parquet(cache / "tri_imu.parquet")
    pd.testing.assert_frame_equal(meta[LABELS], modes[LABELS])
    labels = pd.concat(
        [pd.read_parquet(cache / "imu" / f"{s}.parquet", columns=["label"]) for s in SUBJECTS],
        ignore_index=True,
    ).label
    frame = meta[LABELS + ["activity"]].copy()
    frame["label"] = labels
    frame["truth"] = expand_turn(frame.truth, labels)
    trials = meta.trial.to_numpy()
    ctx = history(x, trials)
    del x
    for i, (train, test) in enumerate(splits(meta, "loso")):
        for col, target in [("previous", meta.truth), ("state", frame.truth)]:
            model = fit_history(ctx[train], target.to_numpy()[train], SEED + i)
            pred, scores = detect(model, ctx[test], trials[test], modes.tri.to_numpy()[test], col == "state")
            frame.loc[test, col] = pred
            if col == "state":
                frame.loc[test, "turn_score"] = scores[:, 3]
        print("Prelazi", SUBJECTS[i], flush=True)
    frame.to_parquet(out / "prelazi.parquet", index=False)
    summarize(frame, out)


def holdout(cache, out):
    """Naknadno poređenje na AB15–AB17, bez menjanja modela na osnovu testa."""
    import joblib

    from project_locoD.gait.model import train_modes

    test_subjects = ("AB15", "AB16", "AB17")
    train, x, quality = dataset(cache / "imu", SUBJECTS, "full")
    meta, new, audit = dataset(cache / "zavrsni", test_subjects, "full")
    if set(train.subject) & set(meta.subject) or set(quality.imu_sha256) & set(audit.imu_sha256):
        raise ValueError("Preklapanje treninga i testa")
    y = train.truth.to_numpy(str)
    fit = train_modes(x, y, "full", SEED)
    trials = meta.trial.to_numpy()
    p = smooth(probabilities(fit, new, MODES), trials)
    modes = np.asarray(MODES)[p.argmax(1)]
    old = fit_history(history(x, train.trial.to_numpy()), y, SEED)
    models = joblib.load(out / "modeli" / "dogadjaji.joblib")
    if tuple(models["subjects"]) != SUBJECTS:
        raise ValueError("Neočekivani ispitanici za obuku")
    ctx = history(new, trials)
    frame = meta[LABELS + ["activity"]].copy()
    frame["label"] = pd.concat(
        [pd.read_parquet(cache / "zavrsni" / f"{s}.parquet", columns=["label"]) for s in test_subjects],
        ignore_index=True,
    ).label
    frame["truth"] = expand_turn(frame.truth, frame.label)
    frame["previous"], _ = detect(old, ctx, trials, modes, False)
    frame["state"], scores = detect(models["turn"], ctx, trials, modes)
    frame["turn_score"] = scores[:, 3]
    target = out / "zavrsni"
    target.mkdir(exist_ok=True)
    audit.to_csv(target / "poreklo.csv", index=False)
    frame.to_parquet(target / "prelazi.parquet", index=False)
    summarize(frame, target)
