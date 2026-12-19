"""Naknadna provera usmerenja butnog senzora. Nije nezavisan završni test."""
import joblib
import numpy as np
import pandas as pd
from .priprema import SUBJECT_DIR
from .obelezja import choose_axis, rotate
from project_locoD.gait.data import discover, read_imu, digest
from .eksperiment import OUT, DATA, MODELS, DETAILS, TEST
from .predikcija import analyze


def main():
    model = joblib.load(MODELS/'zajednicki.joblib')
    roots = discover([SUBJECT_DIR/'Zavrsni_test', SUBJECT_DIR/'Dodatni'])
    result = []
    for sub in TEST:
        catalog = pd.read_csv(DATA/f'{sub}.csv')
        paths = {}
        for row in catalog.itertuples():
            _, date, activity, file = row.trial.split('/')
            path = roots[sub]/date/activity/'imu'/(file+'.mat')
            if digest(path)!=row.imu_sha256:
                raise ValueError(path)
            paths[row.trial] = path
        example = catalog[catalog.activity=='levelground'].sort_values('trial').iloc[0]
        axis, sy, sz = choose_axis(read_imu(paths[example.trial]))
        pred = pd.read_parquet(DETAILS/f'novi_{sub}.parquet')
        test = pred[pred.recording!=example.recording].copy()
        test['axis_svm'] = test.svm
        if axis!='Z':
            for trial,part in test.groupby('trial'):
                frame = rotate(read_imu(paths[trial]),axis)
                decisions,_ = analyze(frame,model)
                pos = ((part['sample'].to_numpy()+1)-120)//10
                np.testing.assert_allclose(decisions.time_s.to_numpy()[pos],part.time_s)
                test.loc[part.index,'axis_svm'] = decisions.svm.to_numpy()[pos]
            test[['trial','time_s','truth','svm','axis_svm']].to_csv(DETAILS/f'ose_{sub}.csv',index=False)
        result.append(dict(subject=sub,calibration=example.trial,excluded_recording=example.recording,
                         std_y=sy,std_z=sz,axis=axis,n=len(test),before=(test.svm==test.truth).mean(),
                         after=(test.axis_svm==test.truth).mean()))
        print(result[-1],flush=True)
    pd.DataFrame(result).to_csv(OUT/'kalibracija.csv',index=False)


if __name__ == '__main__':
    main()
