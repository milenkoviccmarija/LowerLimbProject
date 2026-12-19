"""Poređenje zapisa β iz jednačine 7 i dva klasifikatora sa samo 15 ulaza."""
from concurrent.futures import ProcessPoolExecutor
from .eksperiment import DETAILS, SUBJECTS
import numpy as np
import pandas as pd
from .model import decision_rows, fold_assignment, template_data, load_data, fit, proba
from .obelezja import inputs
from .priprema import MODES


def control(sub):
    meta, z = load_data(sub)
    literal_meta, literal = load_data(sub, literal=True)
    if not meta.equals(literal_meta):
        raise ValueError(sub)
    fold = fold_assignment(meta)
    ends = decision_rows(meta)
    y = meta.truth.to_numpy()[ends]
    result = meta.iloc[ends][['trial','sample','truth']].reset_index(drop=True)
    result['fold'] = fold[ends]
    ann, svm = (np.empty(len(ends), '<U2') for _ in range(2))
    for f in range(1,6):
        mask = (fold!=f) & (fold>0)
        tr = mask[ends]
        for signals, use_svm in ((z,True),(literal,False)):
            templates = template_data(meta, signals, mask)
            x = inputs(signals, ends, templates)
            scale, clf = fit(x[tr], y[tr], extended=use_svm)
            if use_svm:
                svm[~tr] = clf.predict(np.clip(scale.transform(x[~tr]), -5, 5))
            else:
                ann[~tr] = np.array(MODES)[proba((scale,clf),x[~tr]).argmax(1)]
    result['svm15'], result['ann_abs'] = svm, ann
    result.to_parquet(DETAILS/f'kontrola_{sub}.parquet', index=False)
    print(sub, 'ANN abs / SVM15', np.mean(ann==y),np.mean(svm==y),flush=True)


if __name__ == '__main__':
    with ProcessPoolExecutor(2) as executor:
        list(executor.map(control, SUBJECTS))
