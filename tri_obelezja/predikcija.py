"""Analiza jednog IMU snimka bez referentnih oznaka. Samo pet klasa aktivnog hoda."""
import argparse
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from project_locoD.gait.data import read_imu, validate
from .priprema import SENSORS, OUT, CHANNELS
from .obelezja import choose_axis, rotate, trajectories, CYCLE, HOP, inputs, NAMES
from .model import describe, infer

SIGNALS = ['TPDS_x','TPDS_y','KAT_k','CPO_beta_x','CPO_beta_y','phi_rad']


def analyze(imu, model):
    time = validate(imu, SENSORS)[1::2]
    z = trajectories(imu[list(CHANNELS)].to_numpy())
    ends = np.arange(CYCLE-1, len(z), HOP)
    x = inputs(z, ends, model['templates'])
    predictions = infer(model, x, describe(z, ends))
    frame = pd.DataFrame(dict(time_s=time[ends], **predictions))
    if 'svm15' in model:
        scaler, clf = model['svm15']
        frame['svm15'] = clf.predict(np.clip(scaler.transform(x), -5, 5))
    frame[NAMES] = x
    traces = pd.DataFrame(z, columns=SIGNALS)
    traces.insert(0, 'time_s', time)
    return frame, traces


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('imu', type=Path)
    parser.add_argument('--model', default='zajednicki', help='zajednicki ili AB06 do AB21')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--kalibracija', type=Path, help='Poseban snimak hoda po ravnom, samo za zajednički model')
    args = parser.parse_args()
    if args.kalibracija and args.model != 'zajednicki':
        parser.error('Kalibracija je ispitana samo sa zajedničkim modelom.')
    # Učitavati samo modele od poverenja.
    model_path = OUT/'modeli'/f'{args.model}.joblib'
    if not model_path.is_file():
        parser.error(f'Nedostaje obučeni model {model_path.name}. Pogledaj odeljak "Ponavljanje analize" u tri_obelezja/README.md.')
    model = joblib.load(model_path)
    extra = OUT/'modeli'/f'{args.model}_15.joblib'
    if extra.exists():
        model['svm15'] = joblib.load(extra)
    imu = read_imu(args.imu)
    if args.kalibracija:
        if args.kalibracija.resolve()==args.imu.resolve():
            parser.error('Kalibracija zahteva drugi snimak.')
        calibration = read_imu(args.kalibracija)
        validate(calibration,SENSORS)
        axis, *_ = choose_axis(calibration)
        print('Osa iz kalibracije:',axis)
        imu = rotate(imu,axis)
    frame, traces = analyze(imu, model)
    dest = args.out or OUT/'Analize'/args.model/args.imu.stem
    dest.mkdir(exist_ok=True, parents=True)
    frame.to_csv(dest/'odluke.csv', index=False, float_format='%.9g')
    traces.to_csv(dest/'putanje.csv', index=False, float_format='%.9g')
    print('Obuka:', model['subjects'])
    print('Samo aktivni hod. Tokom mirovanja i prelaza odluke nemaju značenje.')
    print(dest)


if __name__ == '__main__':
    main()
