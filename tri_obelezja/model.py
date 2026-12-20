"""Grupisanje po snimku, klasifikatori i obrada novih proba."""
import numpy as np
import pandas as pd
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedGroupKFold
from .priprema import CHANNELS, DATA, MODES
from .obelezja import trajectories, fit_templates, inputs, HOP, CYCLE, WINDOW

SEED = 42


def load_data(sub, literal=False, folder=DATA):
    audit = pd.read_csv(folder/f'{sub}.csv')
    raw = pd.read_parquet(folder/f'{sub}.parquet')
    signals = []
    frames = []
    for i, f in raw.groupby('trial_id', sort=False):
        record = audit.loc[i]
        z = trajectories(f[list(CHANNELS)].to_numpy(), literal=literal)
        signals.append(z)
        t = f.time_s.to_numpy()[1::2]
        labels = f.truth.to_numpy()[1::2]
        row = np.arange(len(t))
        start = np.maximum.accumulate(np.where(np.r_[True, labels[1:]!=labels[:-1]], row, 0))
        frames.append(pd.DataFrame(dict(subject=sub, trial=record.trial, recording=record.recording,
              sample=row, time_s=t, truth=labels, slope=f.slope.to_numpy()[1::2], age=row-start+1)))
    meta = pd.concat(frames, ignore_index=True)
    return meta, np.vstack(signals)


def decision_rows(meta):
    pos = meta['sample'].to_numpy()
    return np.flatnonzero((pos >= CYCLE-1) & ((pos+1) % HOP == 0) & meta.truth.isin(MODES).to_numpy())


def fold_assignment(meta):
    ends = decision_rows(meta)
    m = meta.iloc[ends]
    groups = m.recording.to_numpy()
    fold = {}
    for i, (a, b) in enumerate(StratifiedGroupKFold(n_splits=5).split(m, m.truth, groups)):
        if set(groups[a]) & set(groups[b]) or set(m.truth.iloc[a]) != set(MODES):
            raise ValueError('Neispravna podela')
        fold.update(dict.fromkeys(np.unique(groups[b]), i+1))
    return meta.recording.map(fold).fillna(-1).to_numpy(int)


def template_data(meta, z, train):
    valid = train & (meta['sample'].to_numpy() >= CYCLE-1) & meta.truth.isin(MODES).to_numpy()
    return fit_templates(z[valid], meta.truth.to_numpy()[valid])


def describe(z, ends):
    """Dodatni opis istih putanja kroz poslednjih 1,2 s. Bez novih senzorskih veličina."""
    ends = np.asarray(ends)
    hist = np.lib.stride_tricks.sliding_window_view(z[:, :5], CYCLE, axis=0)[ends-CYCLE+1]
    hist = np.clip(hist, -225, 225)
    short = hist[:, :, -40:]
    centered = (hist-hist.mean(2, keepdims=True))/np.maximum(hist.std(2, keepdims=True), .001)
    corr = (centered@centered.transpose(0,2,1)/CYCLE)[:, *np.triu_indices(5, 1)]
    diff = np.diff(hist, axis=2)
    return np.column_stack([hist.mean(2), hist.std(2), hist.min(2), hist.max(2),
          short.mean(2), short.std(2), np.diff(hist, axis=2).std(2),
          np.abs(np.fft.rfft(hist, axis=2)[:, :, 1:5]).reshape(len(hist), -1)/CYCLE,
          np.mean(hist.reshape(-1, 5, 6, 20), axis=3).reshape(len(hist), -1),
          corr, diff.min(2), diff.max(2), np.abs(diff).mean(2)])


def fit(x, y, extended=False):
    scale = StandardScaler().fit(x)
    xs = np.clip(scale.transform(x), -5., 5.)
    if extended:
        return scale, SVC(C=15, kernel='rbf', cache_size=350).fit(xs, y)
    clf = MLPClassifier(hidden_layer_sizes=(25,), activation='tanh', alpha=.05, batch_size=128,
                        learning_rate_init=.005, random_state=SEED)
    for _ in range(32):
        clf.partial_fit(xs, y, classes=np.array(sorted(MODES)))
    return scale, clf


def proba(model, x):
    scale, clf = model
    return clf.predict_proba(np.clip(scale.transform(x), -5., 5.))[:, [list(clf.classes_).index(m) for m in MODES]]


def infer(models, x, h):
    p = proba(models['ann'], x)
    scale, svm = models['svm']
    combined = np.clip(scale.transform(np.column_stack([x, h])), -5., 5.)
    return dict(ann=np.array(MODES)[p.argmax(1)], confidence=p.max(1),
                svm=svm.predict(combined))


def fit_both(x, h, y):
    return dict(ann=fit(x, y), svm=fit(np.column_stack([x, h]), y, extended=True))
