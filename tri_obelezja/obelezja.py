"""Dva IMU senzora → TPDS, KAT i CPO prema Liu i sar. (2023), jedn. 3–17."""
import numpy as np
from scipy.ndimage import minimum_filter1d, maximum_filter1d
from scipy.signal import butter, sosfilt_zi, sosfilt, lfilter
from scipy.special import softmax
from .priprema import MODES

FS = 100
BINS = 36
CYCLE = 120  # aproksimacija trajanja ciklusa u uzorcima
WINDOW = 50
HOP = 10
GROUPS = ('TPDS', 'KAT', 'CPO')
NAMES = [f'{family}_{mode}' for family in GROUPS for mode in MODES]


def smooth(x, n):
    """Jedn. 4–5. Prava kroz n prethodnih tačaka, ekstrapolirana do t."""
    k = -np.arange(1, n+1, dtype=float)
    d = k - k.mean()
    w = 1/n - k.mean()*d/(d@d)
    return np.convolve(np.pad(x, (n, 0), mode='edge'), np.r_[.1, .9*w], mode='valid')


def tilt(ax, cross, rate):
    """Komplementarni filter u radijanima, zatim konverzija u stepene."""
    gravity = np.arctan2(cross, np.maximum(-ax, .15))
    a = .985
    return np.rad2deg(lfilter([1.], [1., -a], (1-a)*gravity + a*rate/FS,
                            zi=[a*gravity[0]])[0])


def trajectories(values, literal=False):
    """Samo CHANNELS na 200 Hz. Svaka proba ima nezavisno stanje filtera."""
    sos = butter(2, 15., fs=200, output='sos')
    filtered, _ = sosfilt(sos, values, axis=0, zi=sosfilt_zi(sos)[:, :, None]*values[0])
    ax, ay, wz, sx, sz, wy = filtered[1::2].T
    thigh = tilt(ax, ay, wz)
    shank = tilt(sx, sz, -wy)
    speed = smooth(np.rad2deg(wz), 40)
    knee = smooth(shank-thigh, 20)
    raw = np.column_stack((thigh, speed, knee))
    # Prethodnih 1,2 s bez tekućeg uzorka. Zadržati znak centra pri centriranju.
    previous = np.vstack([raw[0], raw[:-1]])
    kw = dict(size=CYCLE, origin=(CYCLE-1)//2, axis=0, mode='nearest')
    lo, hi = minimum_filter1d(previous, **kw), maximum_filter1d(previous, **kw)
    beta = -(lo+hi)/2
    if literal:
        beta[:, :2] = -np.abs(beta[:, :2])
    norm = (raw+beta)*180/np.maximum(hi-lo, [5., 30., 5.])
    phase = (np.arctan2(norm[:, 1], norm[:, 0]) + np.pi) % (2*np.pi)
    return np.column_stack((norm, beta[:, :2], phase))


def bin_index(z):
    return np.floor(z[:, 5]*(BINS/(2*np.pi))).astype(int) % BINS


def gaussian(x):
    """Sredina, inverz kovarijanse i logaritamska konstanta normalizacije."""
    mu = x.mean(axis=0)
    c = (x-mu).T@(x-mu) / max(1, len(x)-1)
    c += np.eye(len(mu))*.01
    return mu, np.linalg.inv(c), -.5*np.linalg.slogdet(c)[1]


def fit_templates(z, truth):
    """Gaussove raspodele samo iz trening dela, odvojene po režimu i fazi."""
    templates = [[], [], []]
    for m in MODES:
        part = z[truth == m]
        if len(part) < BINS:
            raise ValueError('Premalo uzoraka klase '+m)
        b = bin_index(part)
        templates[2].append(gaussian(part[:, 3:5]))
        blocks = [part[b == j] for j in range(BINS)]
        for j, block in enumerate(blocks):
            if len(block) < 8:
                block = part[np.minimum((b-j) % BINS, (j-b) % BINS) <= 1]
            if len(block) < 8:
                block = part
            templates[0].append(gaussian(block[:, :2]))
            templates[1].append(gaussian(block[:, 2:3]))
    return [tuple(np.stack(v) for v in zip(*template)) for template in templates]


def inputs(z, ends, templates):
    """Jedn. 13–17. Pozivalac obezbeđuje da prozor ne prelazi granicu probe."""
    b = bin_index(z)
    columns = []
    for i, (mu, precision, log_constant) in enumerate(templates):
        x = (z[:, :2], z[:, 2:3], z[ends, 3:5])[i]
        scores = []
        for m in range(len(MODES)):
            idx = m*BINS+b if i != 2 else m
            d = x-mu[idx]
            logp = log_constant[idx] - .5*np.einsum('...i,...ij,...j->...', d, precision[idx], d)
            if i != 2:
                # Stabilna suma gustina, bez oduzimanja skoro jednakih prefiksnih suma.
                windows = np.lib.stride_tricks.sliding_window_view(logp, WINDOW)[ends-WINDOW+1]
                logp = np.logaddexp.reduce(windows, axis=1)
            scores.append(logp)
        columns.append(softmax(np.column_stack(scores), axis=1))
    return np.column_stack(columns)


def choose_axis(f):
    gyro = f[['thigh_Gyro_Y','thigh_Gyro_Z']].to_numpy()
    sd_y, sd_z = sosfilt(butter(2,5,fs=200,output='sos'),gyro,axis=0).std(0)
    return ('-Y' if sd_y>sd_z else 'Z'), sd_y, sd_z


def rotate(frame, axis):
    if axis=='-Y':
        frame = frame.copy()
        frame['thigh_Gyro_Z'] = -frame.thigh_Gyro_Y
        frame['thigh_Accel_Y'] = frame.thigh_Accel_Z
    return frame
