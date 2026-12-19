"""Apply the frozen three-sensor system to new subjects without fitting."""
import json
from pathlib import Path

import joblib
import pandas as pd

from .context import apply_history, history
from .data import digest, discover, prepare
from .experiment import dataset
from .metrics import confusion, mode_metrics, system_metrics
from .model import THRESHOLD, predict
from .viewer import export_viewer
from .report import count, example, num, pct


def verify_independent(model, subjects, hashes):
    overlap = set(model["subjects"]) & set(subjects)
    if overlap:
        raise ValueError(f"Training subjects in final test: {sorted(overlap)}")
    if set(hashes) & model["train_hashes"]:
        raise ValueError("A training IMU file is present in the final test")


def holdout(roots, cache, models, out):
    subjects = sorted(discover(roots))
    mode_path = models / "full.joblib"
    detector_path = models / "history.joblib"
    mode = joblib.load(mode_path)
    detector = joblib.load(detector_path)
    verify_independent(mode, subjects, [])
    prepare(roots, cache)
    meta, x, audit = dataset(cache, subjects, "full")
    verify_independent(mode, subjects, audit.imu_sha256)
    trial = meta.trial.to_numpy()
    raw = predict(mode, x, trial)
    pred = apply_history(raw, detector, history(x, trial), trial)
    frame = pd.concat([meta, pred], axis=1)
    details = out / "detalji"
    details.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(details / "predictions_history.parquet", index=False)
    export_viewer(frame, out)
    audit.to_csv(details / "quality.csv", index=False)
    confusion(frame).to_csv(details / "confusion_history.csv")
    confusion(frame, state=True).to_csv(details / "states_history.csv")
    info = dict(training_subjects=mode["subjects"], test_subjects=subjects, threshold=THRESHOLD,
                temperature=mode["temperature"], model_sha256={p.name: digest(p) for p in (mode_path, detector_path)},
                code_sha256={p.name: digest(p) for p in sorted(Path(__file__).parent.glob("*.py"))})
    (details / "run.json").write_text(json.dumps(info, indent=2) + "\n")
    rows = [dict(subject=s, **mode_metrics(g), **system_metrics(g)) for s, g in frame.groupby("subject")]
    metrics = pd.DataFrame(rows).set_index("subject")
    metrics.to_csv(details / "by_subject.csv")
    overall = metrics.mean()
    clip = example(out, roots, "history", True)
    lines = ["# Završna provera na novim osobama", "",
             "[Pregled svih snimaka](pregled.html)", "",
             f"Model je obučen na {', '.join(mode['subjects'])}. Izbor senzora, detektora, temperature i "
             f"praga {num(THRESHOLD)} završen je pre ocenjivanja na {', '.join(subjects)}. "
             "Proverene su oznake ispitanika i kontrolne sume IMU fajlova. Model nije dodatno prilagođavan.", "",
             f"Test obuhvata {count((audit.status == 'ok').sum())} proba. Broj odluka je {count(len(frame))}. "
             f"Isključeno je {count((audit.status != 'ok').sum())} proba. "
             "Svaka osoba ima istu težinu u proseku.", "",
             "| Ispitanik | Pet načina | Makro F1 | Sedam stanja | MAE nagiba | F1 početka prelaza |",
             "|---|---:|---:|---:|---:|---:|"]
    for key, r in [*metrics.iterrows(), ("Prosek", overall)]:
        lines.append(f"| {key} | {pct(r.accuracy)} | {num(r.macro_f1,3)} | {pct(r.state_accuracy)} | "
                     f"{num(r.mae_deg)}° | {num(r.event_f1,3)} |")
    lines += ["", "Tačnost za pet načina hoda ocenjena je u trenucima sa ustaljenom referentnom klasom. "
              "Sedam stanja uključuje i prelaze i grupu ostalih aktivnosti. "
              f"Kada se i uzdržavanje računa kao greška, tačnost svih odluka je {pct(overall.decision_accuracy)}. "
              f"Uz prag sigurnosti, klasifikator pet načina zadržava {pct(overall.coverage)} odluka "
              f"sa tačnošću {pct(overall.selective_accuracy)}.", "",
              f"Na svim referentnim rampama MAE za veličinu nagiba je {num(overall.mae_deg)}°. "
              f"Sistem prijavljuje rampu na {pct(overall.ramp_coverage)} tih prozora, "
              f"sa MAE uključujući smer od {num(overall.signed_mae_deg)}°. "
              f"Detektor prijavljuje {num(overall.false_per_min)} lažnih početaka prelaza u minutu "
              "pri toleranciji od ±0,5 s. Rezultati su ograničeni na isti laboratorijski protokol.", "",
              f"## Primer · {clip}", "", "![Realan test detekcije](primer/timeline.png)", "",
              "[Odluke](primer/windows.csv) · [Intervali](primer/intervals.csv) · [Prelazi](primer/transitions.csv) · "
              "[Metrike](detalji/by_subject.csv) · [Kvalitet](detalji/quality.csv) · [Modeli](detalji/run.json)"]
    (out / "izvestaj.md").write_text("\n".join(lines) + "\n")
    print(out / "izvestaj.md")
