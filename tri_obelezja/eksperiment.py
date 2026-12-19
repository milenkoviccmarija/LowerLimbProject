"""Petostruka provera po osobi i odvojen test na novim osobama."""
import os
os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
import argparse
from concurrent.futures import ProcessPoolExecutor
import joblib
import numpy as np
import pandas as pd
from .priprema import DATA, OUT, MODES
from .model import load_data, decision_rows, fold_assignment, template_data, describe, fit_both, infer
from .obelezja import inputs, NAMES, CYCLE, fit_templates

DETAILS = OUT/'detalji'
MODELS = OUT/'modeli'
SUBJECTS = [f'AB{i:02d}' for i in range(6,22)]
TRAIN = SUBJECTS[:9]
TEST = SUBJECTS[9:]


def save_outputs(meta, ends, x, preds, fold, path):
    frame = meta.iloc[ends].reset_index(drop=True)
    frame['fold'] = fold
    for key, value in preds.items():
        frame[key] = value
    frame['threshold'] = np.where(frame.confidence >= .5, frame.ann, 'None')
    frame[NAMES] = x
    frame.to_parquet(path, index=False)


def personal(sub):
    meta, z = load_data(sub)
    fold = fold_assignment(meta)
    ends = decision_rows(meta)
    h = describe(z, ends)
    y = meta.truth.to_numpy()[ends]
    x_test = np.zeros((len(ends), len(NAMES)))
    pred = dict(ann=np.empty(len(ends), '<U2'), svm=np.empty(len(ends), '<U2'),
                confidence=np.zeros(len(ends)))
    if not np.isin(fold[ends], range(1,6)).all():
        raise ValueError('Nedodeljene probe')
    for f in range(1,6):
        mask = (fold!=f) & (fold>0)
        train = mask[ends]
        templates = template_data(meta, z, mask)
        x = inputs(z, ends, templates)
        clf = fit_both(x[train], h[train], y[train])
        x_test[~train] = x[~train]
        for k, values in infer(clf, x[~train], h[~train]).items():
            pred[k][~train] = values
    save_outputs(meta, ends, x_test, pred, fold[ends], DETAILS/f'licni_{sub}.parquet')
    print(sub, len(ends), 'ANN / SVM', *(round(np.mean(pred[k]==y),5) for k in ('ann','svm')), flush=True)
    # Model za buduće probe. Nikada se ne koristi za ocenjivanje na tim istim probama.
    templates = template_data(meta, z, fold>0)
    x = inputs(z, ends, templates)
    model = dict(templates=templates, subjects=[sub], **fit_both(x, h, y))
    joblib.dump(model, MODELS/f'{sub}.joblib', compress=3)


def independent():
    parts, truths = [], []
    for sub in TRAIN:
        m, z = load_data(sub)
        use = (m['sample'].to_numpy() >= CYCLE-1) & m.truth.isin(MODES).to_numpy()
        parts.append(z[use])
        truths.append(m.truth.to_numpy()[use])
    templates = fit_templates(np.vstack(parts), np.concatenate(truths))
    del truths, parts
    xs, hs, ys = [], [], []
    for sub in TRAIN:
        m,z = load_data(sub)
        ends = decision_rows(m)
        xs.append(inputs(z, ends, templates))
        hs.append(describe(z, ends))
        ys.append(m.truth.to_numpy()[ends])
    print('Obuka na', sum(map(len,ys)), 'odluka', flush=True)
    fitted = fit_both(np.vstack(xs), np.vstack(hs), np.concatenate(ys))
    joblib.dump(dict(templates=templates, subjects=TRAIN, **fitted), MODELS/'zajednicki.joblib', compress=3)
    for sub in TEST:
        m,z = load_data(sub)
        ends = decision_rows(m)
        x = inputs(z, ends, templates)
        preds = infer(fitted, x, describe(z, ends))
        save_outputs(m, ends, x, preds, 0, DETAILS/f'novi_{sub}.parquet')
        print('Novi', sub, np.mean(preds['svm']==m.truth.to_numpy()[ends]), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--test', choices=['licni', 'novi', 'oba'], default='oba')
    parser.add_argument('--jobs', type=int, default=2)
    args = parser.parse_args()
    for p in (DETAILS, MODELS):
        p.mkdir(exist_ok=True, parents=True)
    data = pd.concat([pd.read_csv(DATA/f'{s}.csv') for s in SUBJECTS], ignore_index=True)
    if not data.imu_sha256.is_unique or not data.status.eq('ok').all():
        raise ValueError('Pregledaj duplikate ili izuzete probe pre nastavka.')
    data.to_csv(OUT/'provere.csv', index=False)
    if args.test in ('novi','oba'):
        independent()
    if args.test in ('licni','oba'):
        with ProcessPoolExecutor(args.jobs) as executor:
            list(executor.map(personal, SUBJECTS))


if __name__ == '__main__':
    main()
