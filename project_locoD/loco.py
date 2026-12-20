"""LocoD · Prepoznavanje hoda i procena nagiba iz IMU signala."""
import argparse
from importlib.metadata import version
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import joblib
import numpy as np

# Podržani su i pokretanje fajla i pokretanje paketa iz zajedničkog korena.
PROJECT = Path(__file__).resolve().parent
ROOT = PROJECT.parent
if not __package__:
    sys.path.insert(0, str(ROOT))

from project_locoD.gait.angles import unseen_angles
from project_locoD.gait.context import apply_history, compare_history, history
from project_locoD.gait.data import HOP, HZ, WIDTH, digest, discover, prepare, read_imu, windows
from project_locoD.gait.experiment import evaluate
from project_locoD.gait.holdout import holdout
from project_locoD.gait.model import PROFILES, THRESHOLD, matrix, predict
from project_locoD.gait.plot import trial_outputs
from project_locoD.gait.report import report, trial_report

TRAIN = ROOT / "Ispitanici/Obuka"
TEST = ROOT / "Ispitanici/Zavrsni_test"
MODELS = PROJECT / "Modeli"
REPORTS = PROJECT / "Rezultati"
BENCHMARK = ["full", "thigh", "baseline", "pair", "offline"]


def analyze(path, profile, model_dir, out, events_model=None):
    base = "full" if profile in ("history", "detaljno") else profile
    model_path = model_dir / f"{base}.joblib"
    if not model_path.exists():
        raise ValueError("Nedostaje obučeni model. Prvo pokreni python3 project_locoD/loco.py run.")
    # Only load joblib files trained locally or from a trusted source.
    model = joblib.load(model_path)
    if (model["hz"], model["width"], model["hop"], model["profile"], model["sklearn"]) != (
            HZ, WIDTH, HOP, base, version("scikit-learn")):
        raise ValueError("Model nije kompatibilan sa ovom verzijom obrade.")
    frame = read_imu(path)
    time, ends, features = windows(frame, PROFILES[base])
    x = matrix(features, base)
    trial = np.zeros(len(x), dtype=int)
    pred = predict(model, x, trial)
    hashes = {model_path.name: digest(model_path)}
    if profile == "history":
        path_history = model_dir / "history.joblib"
        extra = joblib.load(path_history)
        pred = apply_history(pred, extra, history(x, trial), trial)
        hashes[path_history.name] = digest(path_history)
    if profile == "detaljno":
        from istrazivanje.primena import apply
        if not events_model or not events_model.is_file():
            raise ValueError("Nedostaje model događaja. Pokreni python3 -m istrazivanje.")
        events = joblib.load(events_model)
        if list(events["subjects"]) != list(model["subjects"]):
            raise ValueError("Različiti ispitanici za obuku modela.")
        pred = apply(events, frame, x, pred, out)
        hashes[events_model.name] = digest(events_model)
    pred.insert(0, "time_s", time[ends])
    pred = pred.drop(columns=["median_baseline", "ramp_magnitude"])
    intervals, events = trial_outputs(frame, pred, path.stem, out)
    key = digest(path)
    info = dict(input=path.name, sha256=key, model_sha256=hashes, profile=profile,
                training_subjects=model["subjects"], exact_training_file=key in model["train_hashes"],
                sensors=PROFILES[base], samples=len(frame), fs_hz=HZ, windows=len(pred),
                confidence_threshold=THRESHOLD, temperature=model["temperature"])
    (out / "run.json").write_text(json.dumps(info, indent=2) + "\n")
    trial_report(info, intervals, events, out)
    print(out / "izvestaj.md")


def benchmark(roots, cache, out, models):
    subjects = sorted(discover(roots))
    protocol = "loso" if len(subjects) > 1 else "recording"
    target = out / ("LOSO" if protocol == "loso" else subjects[0])
    details = target / "detalji"
    prepare(roots, cache)
    evaluate(cache, subjects, details, models, protocol, BENCHMARK)
    compare_history(cache, subjects, details, models, protocol)
    if protocol == "loso":
        unseen_angles(cache, subjects, details)
    report(target, roots)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    train = sub.add_parser("run", help="Obuči modele i uporedi rasporede senzora")
    train.add_argument("--roots", type=Path, nargs="+", default=[TRAIN])
    train.add_argument("--out", type=Path)
    train.add_argument("--models", type=Path)
    train.add_argument("--holdout", type=Path, help="Posle obuke proveri model na izdvojenim osobama")
    test = sub.add_parser("holdout", help="Proveri sačuvani model na novim osobama")
    test.add_argument("--roots", type=Path, nargs="+", default=[TEST])
    test.add_argument("--models", type=Path, default=MODELS)
    test.add_argument("--out", type=Path)
    refresh = sub.add_parser("report", help="Obnovi izveštaj iz sačuvanih predikcija")
    refresh.add_argument("out", type=Path, nargs="?", default=REPORTS / "LOSO")
    refresh.add_argument("--roots", type=Path, nargs="+", default=[TRAIN])
    demo = sub.add_parser("predict", help="Analiziraj jedan IMU fajl bez oznaka")
    demo.add_argument("imu", type=Path)
    demo.add_argument("--profile", choices=["thigh", "full", "history", "detaljno"], default="history")
    demo.add_argument("--events-model", type=Path,
                      default=ROOT / "istrazivanje/Rezultati/modeli/dogadjaji.joblib")
    demo.add_argument("--out", type=Path)
    demo.add_argument("--models", type=Path, default=MODELS)
    args = parser.parse_args()

    if args.command == "predict":
        folder = REPORTS / "Analize"
        if args.profile == "detaljno":
            folder = folder / "detaljno"
        analyze(args.imu, args.profile, args.models, args.out or folder / args.imu.stem, args.events_model)
        return
    if args.command == "report":
        report(args.out, args.roots)
        return

    # Keep intermediate features off the project tree and custom runs separate.
    with TemporaryDirectory(prefix="locod-") as tmp:
        cache = Path(tmp)
        if args.command == "holdout":
            folder = REPORTS if args.roots == [TEST] and args.models == MODELS else REPORTS / "Eksperiment"
            holdout(args.roots, cache, args.models, args.out or folder / "Zavrsni_test")
            return
        out = args.out or (REPORTS if args.roots == [TRAIN] else REPORTS / "Eksperiment")
        models = args.models or (MODELS if out == REPORTS else out / "Modeli")
        benchmark(args.roots, cache, out, models)
        if args.holdout:
            holdout([args.holdout], cache / "test", models, out / "Zavrsni_test")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, FileNotFoundError) as exc:
        raise SystemExit(str(exc)) from exc
