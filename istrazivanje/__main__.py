"""Zajednička analiza LocoD i TPDS/KAT/CPO na podacima Camargo."""

import argparse
import json
import os
import shutil
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pandas as pd

from project_locoD.gait.data import digest, prepare

from . import ablacija, ciklusi, laboratorija, nagib, prelazi, primena, senzori
from .izvestaj import report
from .zajednicko import LABELS, ROOT, SEED, SUBJECTS, TRAIN

OUT = ROOT / "istrazivanje/Rezultati"
TEST = ROOT / "Ispitanici/Zavrsni_test"


def original():
    """Ponavlja i originalne eksperimente na 16 osoba samo na zahtev."""

    def run(*args):
        subprocess.run([sys.executable, "-m", *args], check=True, cwd=ROOT)

    run("project_locoD.loco", "run", "--holdout", str(TEST))
    tri = ROOT / "tri_obelezja/Rezultati"
    extra = tri / "ponovljeni_test"
    run("project_locoD.loco", "holdout", "--roots", "Ispitanici/Dodatni", "--out", str(extra))
    for module in ["priprema", "eksperiment", "kontrola", "izvoz", "kalibracija"]:
        run("tri_obelezja." + module)
    shutil.copyfile(extra / "detalji/predictions_history.parquet", tri / "detalji/locod_AB18_AB21.parquet")
    run("tri_obelezja.rezultati")
    run("tri_obelezja.dijagrami", "--obnovi")


def verify(out):
    base = pd.read_parquet(out / "senzori.parquet", columns=LABELS)
    if set(base.subject) != set(SUBJECTS) or base.duplicated(["trial", "time_s"]).any():
        raise ValueError("Neispravna podela ispitanika ili ponovljena odluka")
    for name in ("obelezja", "nagib", "senzori"):
        frame = pd.read_parquet(out / f"{name}.parquet")
        pd.testing.assert_frame_equal(base, frame[LABELS], check_exact=True)
        summary = pd.read_csv(out / f"{name}.csv", index_col="method")
        for method in frame.columns.drop(LABELS):
            actual = (frame[method] == frame.truth).groupby(frame.subject).mean()
            np.testing.assert_allclose(summary.loc[method, "accuracy"], actual.mean(), atol=1e-10)
    audit = pd.read_csv(out / "poreklo.csv")
    if not audit.imu_sha256.is_unique or set(audit.subject) != set(SUBJECTS):
        raise ValueError("Duplikati IMU proba ili pogrešna grupa")
    folds = pd.read_csv(out / "nagib_podele.csv")
    if len(folds) != len(SUBJECTS) ** 2 or folds.duplicated(["test", "predicted_for"]).any():
        raise ValueError("Nedostaju podele za procenu nagiba")
    for row in folds.itertuples():
        if set(row.trained_on.split()) != set(SUBJECTS) - {row.test, row.predicted_for}:
            raise ValueError("Preklapanje obuke regresora sa osobom za predikciju")
    for folder in (out, out / "zavrsni"):
        info = pd.read_csv(folder / "prelazi_osobe.csv")
        subset = info[info.detector == "TURN"]
        details = pd.read_csv(folder / "prelazi_tip.csv")
        if (
            subset.n_events.sum() != details.reference.sum()
            or subset.matched_events.sum() != details.matched.sum()
        ):
            raise ValueError("Nepoklopljeni počeci prelaza")
        mat = pd.read_csv(folder / "stanja.csv", index_col=0)
        if mat.to_numpy().sum() != pd.read_csv(folder / "poreklo.csv").windows.sum():
            raise ValueError("Matrica stanja ne pokriva sve prozore")
    cycles = pd.read_parquet(out / "ciklusi.parquet")
    if not ((cycles.hs_s < cycles.to_s) & (cycles.to_s < cycles.next_hs_s)).all():
        raise ValueError("Pogrešan redosled događaja")
    with np.load(out / "ciklusi.npz") as data:
        np.testing.assert_array_equal(data["grid"], np.arange(101))
        curves = data["gyro"]
        if curves.shape != (len(cycles), 3, 101) or not np.isfinite(curves).all():
            raise ValueError("Nepotpune normalizovane putanje")
    print(f"Potvrđeno {len(base)} zajedničkih odluka i {len(cycles)} ciklusa", flush=True)


def manifest(out):
    packages = [
        "numpy",
        "pandas",
        "scipy",
        "mat-io",
        "pyarrow",
        "joblib",
        "scikit-learn",
        "xgboost",
        "matplotlib",
    ]
    files = [
        p
        for folder in ("istrazivanje", "project_locoD", "tri_obelezja")
        for p in (ROOT / folder).rglob("*.py")
    ]
    config = {
        "subjects": SUBJECTS,
        "protocol": "LOSO",
        "test": ["AB15", "AB16", "AB17"],
        "seed": SEED,
        "python": sys.version.split()[0],
        "packages": {p: version(p) for p in packages},
        "code_sha256": {str(p.relative_to(ROOT)): digest(p) for p in sorted(files)},
        "event_model_sha256": digest(out / "modeli/dogadjaji.joblib"),
    }
    (out / "run.json").write_text(json.dumps(config, indent=2) + "\n")


def run_all(cache, out):
    import xgboost  # noqa: F401

    prepare([TRAIN / s for s in SUBJECTS], cache / "imu")
    prepare([TEST / s for s in ("AB15", "AB16", "AB17")], cache / "zavrsni")
    laboratorija.prepare_lab(cache)
    ablacija.evaluate(cache, out)
    senzori.evaluate(cache, out)
    nagib.evaluate(cache, out)
    ciklusi.evaluate(cache, out)
    prelazi.evaluate(cache, out)
    primena.train(cache, out)
    prelazi.holdout(cache, out)
    verify(out)
    from project_locoD.loco import MODELS, analyze

    example = TEST / "AB17/11_11_2018/levelground/imu/levelground_ccw_normal_01_01.mat"
    if (MODELS / "full.joblib").exists() and example.exists():
        analyze(example, "detaljno", MODELS, out / "primer", out / "modeli/dogadjaji.joblib")
    manifest(out)
    report(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--izvestaj", action="store_true", help="Ponovo iscrtaj slike i izveštaj iz CSV tabela"
    )
    group.add_argument("--proveri", action="store_true", help="Proveri lokalne predikcije bez obuke")
    group.add_argument(
        "--sve", action="store_true", help="Obnovi i zameni i ranije modele i rezultate oba projekta"
    )
    parser.add_argument("--out", type=Path, default=OUT, help="Odredište zajedničkih rezultata")
    args = parser.parse_args()
    out = args.out.resolve()
    if args.izvestaj:
        report(out)
    elif args.proveri:
        verify(out)
    else:
        if args.sve:
            original()
        out.parent.mkdir(exist_ok=True, parents=True)
        with TemporaryDirectory(prefix="camargo-", dir=out.parent) as work:
            cache = Path(work)
            staged = cache / "rezultati"
            staged.mkdir()
            run_all(cache, staged)
            # Rezultati se objavljuju tek posle svih provera.
            shutil.copytree(staged, out, dirs_exist_ok=True)
        print(out / "izvestaj.md")


if __name__ == "__main__":
    main()
