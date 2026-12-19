"""Ponovljiv obračun svih tabela iz sačuvanih test odluka."""
from .priprema import ROOT
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score
from .eksperiment import DETAILS, OUT, MODES, SUBJECTS, TEST, NAMES

OLD = ROOT / 'project_locoD/Rezultati/Zavrsni_test/detalji/predictions_history.parquet'


def check(f):
    if f.duplicated(['trial','sample']).any() or not f.truth.isin(MODES).all():
        raise ValueError('Pogrešan skup test prozora')
    if not np.allclose(f[NAMES].to_numpy().reshape(-1,3,5).sum(axis=2),1):
        raise ValueError('Zbir mora biti jedan za svaku grupu')
    if f.groupby('recording').fold.nunique().max()!=1:
        raise ValueError('Snimak se pojavljuje u više podela')


def read(protocol):
    frames = []
    for sub in (SUBJECTS if protocol=='licni' else TEST):
        f = pd.read_parquet(DETAILS/f'{protocol}_{sub}.parquet')
        if protocol=='licni':
            ctrl = pd.read_parquet(DETAILS/f'kontrola_{sub}.parquet')
            cols = ['trial','sample','truth','fold']
            pd.testing.assert_frame_equal(f[cols], ctrl[cols])
            f[['svm15','ann_abs']] = ctrl[['svm15','ann_abs']]
        frames.append(f)
    all_data = pd.concat(frames,ignore_index=True)
    check(all_data)
    return all_data


def compare_old(new):
    old = pd.concat([pd.read_parquet(p,columns=['trial','time_s','truth','mode'])
                     for p in [OLD,DETAILS/'locod_AB18_AB21.parquet']], ignore_index=True)
    old = old[old.truth.isin(MODES)].copy()
    # Isti trenuci odluke za oba sistema. Spajanje po probi i vremenu do mikrosekunde.
    for f in [old,new]:
        f['us'] = (f.time_s*1e6).round().astype(np.int64)
    key = ['trial','us','truth']
    if len(old)!=len(new):
        raise ValueError('Različiti brojevi odluka')
    new = new.merge(old[key+['mode']],on=key,how='left',validate='one_to_one')
    if new['mode'].isna().any():
        raise ValueError('Nisu iste referentne oznake ili trenuci')
    return new.rename(columns={'mode':'locod'})


def stats(f, model):
    y, pred = f.truth, f[model]
    c = confusion_matrix(y, pred, labels=[*MODES,'None'])[:5]
    recall = np.diag(c[:,:5])/c.sum(axis=1)
    return dict(n=len(y), accuracy=(y==pred).mean(), balanced_accuracy=recall.mean(),
                macro_f1=f1_score(y,pred,labels=list(MODES),average='macro'),
                coverage=(pred!='None').mean(), **dict(zip(MODES,recall)))


def main():
    report, people, angles = [], [], []
    personal = read('licni')
    common = compare_old(read('novi'))
    personal.groupby(['subject','fold','recording']).size().rename('windows').to_csv(OUT/'podele.csv')
    for protocol, frame, models in [
        ('licni', personal, ['ann_abs','ann','threshold','svm15','svm']),
        ('novi_15_17',common[common.subject.isin(TEST[:3])],['ann','threshold','svm','locod']),
        ('novi_18_21',common[common.subject.isin(TEST[3:])],['ann','threshold','svm','locod']),
        ('novi_svi',common,['ann','threshold','svm','locod'])]:
        for model in models:
            metrics = pd.DataFrame([dict(subject=s, **stats(g,model)) for s,g in frame.groupby('subject')])
            people.append(metrics.assign(protocol=protocol,model=model))
            averages = metrics.drop(columns=['n','subject']).mean().to_dict()
            report.append(dict(protocol=protocol, model=model, n=len(frame), subjects=len(metrics),
                sd=metrics.accuracy.std(), **averages))
            counts = confusion_matrix(frame.truth,frame[model],labels=[*MODES,'None'])[:5]
            table = pd.DataFrame(counts,index=MODES,columns=[*MODES,'None'])
            table.to_csv(DETAILS/f'matrica_{protocol}_{model}.csv', index_label='truth')
        if protocol in ('licni','novi_svi'):
            for a,g in frame[frame.truth.isin(['RA','RD'])].groupby('slope'):
                angles.append(dict(protocol=protocol, slope=a, n=len(g), accuracy=(g.truth==g.svm).mean(),
                    reversed=(g.svm==('RA' if a<0 else 'RD')).sum(), as_LW=(g.svm=='LW').sum()))
    pd.DataFrame(angles).to_csv(OUT/'rampe.csv',index=False)
    full = pd.DataFrame(report)
    full.to_csv(OUT/'prosek.csv',index=False)
    pd.concat(people).to_csv(OUT/'ispitanici.csv',index=False)
    ref = [('SA','SD',.56),('SD','SA',.67),('RA','RD',1.30),('RD','RA',1.61)]
    rows=[]
    for y,p,v in ref:
        part = personal[personal.truth==y]
        err = part.svm==p
        rows.append(dict(truth=y,pred=p,n=len(part),errors=err.sum(),pooled_pct=100*err.mean(),
                         subject_mean_pct=100*err.groupby(part.subject).mean().mean(),paper_pct=v))
    pd.DataFrame(rows).to_csv(OUT/'smerovi.csv',index=False)
    sample = common[common.trial.eq('AB17/11_11_2018/ramp/ramp_3_l_01_01')]
    sample.to_csv(OUT/'primer_AB17.csv', index=False)
    print(full[['protocol','model','n','accuracy','sd','macro_f1']].to_string(index=False))


if __name__ == '__main__':
    main()
