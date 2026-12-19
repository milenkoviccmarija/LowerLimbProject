"""Sačuvaj izvedene putanje, ulaze SVM-a i lične SVM modele sa samo 15 ulaza."""
import joblib
import numpy as np
import pandas as pd
from itertools import combinations
from .eksperiment import OUT, SUBJECTS, MODELS, DETAILS
from .model import describe, fit, load_data, decision_rows, inputs
from .predikcija import SIGNALS
from .obelezja import NAMES

EXPORT = OUT/'obelezja'
V = SIGNALS[:5]
EXTRA = [f'{key}_{v}' for key in ('mean','sd','min','max','mean40','sd40','sd_diff') for v in V]
EXTRA += [f'fft{k}_{v}' for v in V for k in range(1,5)]
EXTRA += [f'block{k}_{v}' for v in V for k in range(1,7)]
EXTRA += [f'corr_{a}_{b}' for a,b in combinations(V,2)]
EXTRA += [f'{key}_{v}' for key in ('min_diff','max_diff','mean_abs_diff') for v in V]


def export(sub):
    meta,z = load_data(sub)
    ends = decision_rows(meta)
    f = pd.read_parquet(DETAILS/f'licni_{sub}.parquet')
    pd.testing.assert_frame_equal(meta.iloc[ends].reset_index(drop=True), f[meta.columns])
    signal = meta[['trial','sample','time_s','truth']].copy()
    signal[SIGNALS] = z.astype('float32')
    signal.to_parquet(EXPORT/f'putanje_{sub}.parquet',index=False,compression='zstd')
    extra = pd.DataFrame(describe(z, ends),columns=EXTRA)
    stored = pd.concat([f[['trial','sample','time_s','fold','truth',*NAMES]],extra],axis=1)
    stored.to_parquet(EXPORT/f'ulazi_{sub}.parquet', index=False,compression='zstd')
    if sub=='AB17':
        stored[stored.trial.str.endswith('ramp_3_l_01_01')].to_csv(OUT/'primer_125_AB17.csv',index=False)
    # Za buduće probe. Ne upotrebljavati obučeni model za izračunavanje rezultata obuke.
    templates = joblib.load(MODELS/f'{sub}.joblib')['templates']
    model = fit(inputs(z, ends, templates), f.truth.to_numpy(), extended=True)
    joblib.dump(model,MODELS/f'{sub}_15.joblib',compress=3)
    print(sub,len(stored),flush=True)


if __name__=='__main__':
    EXPORT.mkdir(exist_ok=True,parents=True)
    for sub in SUBJECTS:
        export(sub)
