"""Čitanje MAT parova i provera porekla proba. Pokrenuti iz korena projekta."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from project_locoD.gait.data import ACTIVITIES, digest, discover, read_imu, reference, validate

PROJECT = Path(__file__).resolve().parent
ROOT = PROJECT.parent
SUBJECT_DIR = ROOT / "Ispitanici"
OUT = PROJECT / "Rezultati"
DATA = OUT / 'podaci'
SENSORS = ('thigh', 'shank')
CHANNELS = ('thigh_Accel_X', 'thigh_Accel_Y', 'thigh_Gyro_Z',
            'shank_Accel_X', 'shank_Accel_Z', 'shank_Gyro_Y')
MODES = ('LW', 'SA', 'SD', 'RA', 'RD')


def read_subject(sub, folder):
    rows, frames = [], []
    for activity in ACTIVITIES:
        pairs = {path.parent.parent / 'imu' / path.name for kind in ('imu', 'conditions')
                 for path in folder.glob(f'*/{activity}/{kind}/*.mat') if not path.name.startswith('.')}
        if not pairs:
            raise ValueError(f'{sub} missing {activity}')
        for path in sorted(pairs):
            labels = path.parent.parent / 'conditions' / path.name
            prefix = f'{sub}/{path.parents[2].name}/{activity}/'
            row = dict(subject=sub, trial=prefix+path.stem, activity=activity, status='ok')
            rows.append(row)
            try:
                row.update(imu_sha256=digest(path), conditions_sha256=digest(labels))
                imu = read_imu(path)
                t = validate(imu, SENSORS)
                recording, _, truth, incline = reference(labels, t)
            except (ValueError, KeyError, TypeError, OSError) as exc:
                row.update(status='excluded', reason=str(exc))
                continue
            row.update(recording=prefix+recording.casefold(), samples=len(imu))
            frame = imu.loc[:, ['time_s', *CHANNELS]].copy()
            frame.attrs.clear()
            frame['trial_id'] = len(rows)-1
            frame['truth'] = truth
            frame['slope'] = incline
            frames.append(frame)
    return pd.DataFrame(rows), pd.concat(frames, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dodatni', type=Path, default=SUBJECT_DIR/'Dodatni')
    parser.add_argument('--subjects', nargs='+')
    args = parser.parse_args()
    DATA.mkdir(parents=True, exist_ok=True)
    subjects = discover([SUBJECT_DIR/'Obuka', SUBJECT_DIR/'Zavrsni_test', args.dodatni])
    for sub in (args.subjects or sorted(subjects)):
        audit, raw = read_subject(sub, subjects[sub])
        audit.to_csv(DATA / f'{sub}.csv', index=False)
        raw.to_parquet(DATA / f'{sub}.parquet', index=False, compression='zstd')
        print(sub, audit.status.value_counts().to_dict(), len(raw), flush=True)


if __name__ == '__main__':
    main()
