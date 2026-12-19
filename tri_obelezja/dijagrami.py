"""Nacrtaj TPDS, KAT i CPO iz putanja ili sačuvanih proseka po osobi."""

import argparse

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse
import numpy as np
import pandas as pd

from .priprema import OUT, ROOT
from .obelezja import BINS, CYCLE

# Redosled i oznaka klase su isti na svim slikama.
STYLE = {
    'LW': ('Hod po ravnom', '#26374C', 'o'),
    'RA': ('Uspon uz rampu', '#00836C', '^'),
    'RD': ('Silazak niz rampu', '#2267C6', 'v'),
    'SA': ('Uspon uz stepenice', '#CE4B15', 's'),
    'SD': ('Silazak niz stepenice', '#893FA8', 'D'),
}
FG, SUB, GRID, EMPH = '#172F46', '#425970', '#DCE4E9', '#245694'
FOLDER = OUT / 'dijagrami'
PHASE = (np.arange(BINS) + 0.5) * 360 / BINS
VARS = ['TPDS_x', 'TPDS_y', 'KAT_k']
BETA = ['CPO_beta_x', 'CPO_beta_y']


def summarize(paths):
    """Prvo proseci uzoraka jedne osobe, zatim jednaka težina svake osobe."""
    phases, centers = [], []
    for path in paths:
        who = path.stem.split('_')[-1]
        f = pd.read_parquet(path, columns=['sample', 'truth', 'phi_rad', *VARS, *BETA])
        f = f[(f['sample'] >= CYCLE - 1) & f.truth.isin(STYLE)].copy()
        if not np.isfinite(f[[*VARS, *BETA, 'phi_rad']].to_numpy()).all():
            raise ValueError(f'Neispravna putanja za {who}')
        f['bin'] = np.floor(f.phi_rad.astype(float) * BINS / (2 * np.pi)).astype(int) % BINS
        for by, cols, target in [(['truth', 'bin'], VARS, phases), (['truth'], BETA, centers)]:
            grouped = f.groupby(by, sort=True)
            rows = grouped[cols].mean()
            rows['n'] = grouped.size()
            rows['subject'] = who
            target.append(rows.reset_index())
    return pd.concat(phases, ignore_index=True), pd.concat(centers, ignore_index=True)


def check(p, c):
    people = sorted(c.subject.unique())
    if len(people) < 2:
        raise ValueError('Potrebne su najmanje dve osobe.')
    for frame, dims, keys in [
        (p, [people, STYLE.keys(), range(BINS)], ['subject', 'truth', 'bin']),
        (c, [people, STYLE.keys()], ['subject', 'truth']),
    ]:
        observed = frame.set_index(keys).index
        expected = pd.MultiIndex.from_product(dims)
        if not observed.is_unique or not observed.sort_values().equals(expected.sort_values()):
            raise ValueError('Nedostaje osoba, klasa ili deo faze.')
        if not (frame.n > 0).all() or not np.isfinite(frame.select_dtypes('number')).all().all():
            raise ValueError('Neispravne vrednosti.')
    pd.testing.assert_series_equal(
        p.groupby(['subject', 'truth']).n.sum().sort_index(), c.set_index(['subject', 'truth']).n.sort_index()
    )


def label(x):
    return f'{x:.1f}'.replace('.', ',').replace('-', '−')


def text(fig, x, y, s, size=12, weight='normal', color=FG, align='left'):
    return fig.text(x, y, s, fontsize=size, fontweight=weight, ha=align, va='center', color=color)


def rule(fig, x, x2, y):
    fig.add_artist(Line2D([x, x2], [y, y], transform=fig.transFigure, color=GRID, lw=0.9))


def page(num, code, title, subtitle, c, foot):
    fig = plt.figure(figsize=(14, 8.6), facecolor='white')
    text(fig, 0.052, 0.946, f'{num:02d}   /   03      •      {code}', 11.5, 'bold', EMPH)
    text(
        fig,
        0.954,
        0.946,
        f'CAMARGO     /     {c.subject.nunique()} ISPITANIKA     /     100 Hz',
        10.4,
        'bold',
        SUB,
        'right',
    )
    text(fig, 0.05, 0.876, title, 24, 'bold')
    text(fig, 0.052, 0.818, subtitle, 12.5, color=SUB)
    rule(fig, 0.052, 0.954, 0.779)
    rule(fig, 0.052, 0.954, 0.108)
    text(fig, 0.052, 0.068, foot, 10.7, color=SUB)
    text(fig, 0.954, 0.068, 'TPDS   ·   KAT   ·   CPO', 10, 'bold', EMPH, 'right')
    return fig


def axes(fig, bounds, xlim, ylim, xticks, yticks, xlabel, ylabel):
    ax = fig.add_axes(bounds)
    ax.set(xlim=xlim, ylim=ylim, xticks=xticks, yticks=yticks)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=7, labelsize=10.5, colors=SUB)
    ax.set_axisbelow(True)
    ax.grid(color=GRID, lw=0.77)
    ax.axhline(0, color='#A6B5C6', lw=1, zorder=1)
    if xlim[0] < 0:
        ax.axvline(0, color='#A6B5C6', lw=1, zorder=1)
    ax.set_xlabel(xlabel, labelpad=11, fontsize=12, color=FG)
    ax.set_ylabel(ylabel, labelpad=10, fontsize=12, color=FG)
    return ax


def sidebar(fig, code, data):
    start = 0.555 if code == 'TPDS' else 0.615
    text(fig, start, 0.728, 'NAČIN HODA', 10.6, 'bold', SUB)
    if code == 'CPO':
        text(fig, 0.858, 0.728, 'βx  (°)', 10.6, 'bold', SUB, 'right')
        text(fig, 0.953, 0.728, 'βy  (°/s)', 10.6, 'bold', SUB, 'right')
    else:
        text(
            fig,
            0.953,
            0.728,
            'PUTANJE PO OSOBI' if code == 'TPDS' else 'KAT ZA φ OD 30° DO 40°',
            10.1,
            'bold',
            SUB,
            'right',
        )
    for i, (m, (name, col, marker)) in enumerate(STYLE.items()):
        y = 0.66 - i * 0.103
        rule(fig, start, 0.953, y + 0.051)
        fig.add_artist(
            Line2D(
                [start + 0.006],
                [y],
                color=col,
                marker=marker,
                markersize=8,
                transform=fig.transFigure,
                ls='none',
            )
        )
        text(fig, start + 0.024, y, m, 12.5, 'bold', col)
        text(fig, start + 0.061, y, name, 11.6, color=FG)
        values = data[m]
        if code == 'TPDS':
            small = fig.add_axes(
                [0.846, y - 0.046, 0.106, 0.092], xlim=(-115, 115), ylim=(-115, 115), aspect='equal'
            )
            small.axis('off')
            for a in values:
                small.plot(*close(a[:, :2]), color=col, alpha=0.18, lw=0.72)
            small.plot(*close(values.mean(0)[:, :2]), color=col, lw=1.65)
        elif code == 'KAT':
            text(fig, 0.947, y, label(values[:, 3, 2].mean()), 13, 'bold', col, 'right')
        else:
            x1, x2 = values.mean(0)
            text(fig, 0.858, y, label(x1), 12.3, 'bold', col, 'right')
            text(fig, 0.953, y, label(x2), 12.3, 'bold', col, 'right')


def close(xy):
    return np.vstack([xy, xy[0]]).T


def plot_phase(p, c):
    data = {
        m: p[p.truth == m].sort_values(['subject', 'bin'])[VARS].to_numpy().reshape(-1, BINS, 3)
        for m in STYLE
    }
    fig = page(
        1,
        'TPDS',
        'Fazna putanja butine',
        'Svaka tačka na krivoj povezuje prosečan ugao butine i njenu prosečnu ugaonu brzinu za jedan od 36 faznih intervala.',
        c,
        'Na malim grafikonima tanke linije prikazuju proseke pojedinačnih ispitanika, a deblja linija prosek grupe.',
    )
    ax = axes(
        fig,
        [0.118, 0.205, 0.318, 0.518],
        (-98, 98),
        (-98, 98),
        range(-80, 81, 40),
        range(-80, 81, 40),
        'Normalizovani ugao butine, x',
        'Normalizovana ugaona brzina, y',
    )
    ax.set_aspect('equal')
    for i, (m, (_, col, mark)) in enumerate(STYLE.items()):
        xy = data[m].mean(0)
        ax.plot(
            *close(xy[:, :2]),
            color=col,
            lw=2.2,
            marker=mark,
            ms=5.8,
            markevery=list(range(i, BINS, 6)),
            mec='white',
            mew=0.6,
        )
    sidebar(fig, 'TPDS', data)
    yield 'TPDS', fig

    fig = page(
        2,
        'KAT',
        'Ugao kolena kroz fazu koraka',
        'Svaka linija prikazuje srednji normalizovani ugao kolena u faznim intervalima širine 10°.',
        c,
        'Stepeni označavaju fazu φ izračunatu iz kretanja butine. Normalizovani ugao kolena je bezdimenziona veličina.',
    )
    ax = axes(
        fig,
        [0.099, 0.205, 0.469, 0.518],
        (0, 360),
        (-85, 95),
        range(0, 361, 60),
        range(-80, 81, 40),
        'Faza koraka φ (°)',
        'Normalizovani ugao kolena',
    )
    ax.axvspan(30, 40, color='#E4EAF1', zorder=0)
    ax.axvline(35, color='#879CB3', ls='--', lw=1.15)
    for m, (_, col, mark) in STYLE.items():
        v = data[m].mean(0)[:, 2]
        ax.plot(
            PHASE,
            v,
            color=col,
            lw=2.35,
            marker=mark,
            markevery=[3, 9, 15, 21, 27, 33],
            ms=6.6,
            mec='white',
            mew=0.75,
        )
    sidebar(fig, 'KAT', data)
    yield 'KAT', fig


def plot_center(c):
    fig = page(
        3,
        'CPO',
        'Pomeraj centra fazne putanje',
        'Mali simboli prikazuju prosek svake osobe za jedan način hoda. Veliki simboli su proseci grupe.',
        c,
        'Svaka elipsa obuhvata 50% verovatnoće u Gausovom modelu raspodele proseka po osobi.',
    )
    ax = axes(
        fig,
        [0.096, 0.205, 0.468, 0.518],
        (-25, 20),
        (-75, 30),
        range(-20, 21, 10),
        range(-60, 21, 20),
        'Pomeraj ugla butine βx (°)',
        'Pomeraj ugaone brzine βy (°/s)',
    )
    data = {m: c[c.truth == m].sort_values('subject')[BETA].to_numpy() for m in STYLE}
    for m, (_, col, mark) in STYLE.items():
        x = data[m]
        center = x.mean(0)
        eig, v = np.linalg.eigh(np.cov(x.T))
        diam = 2 * np.sqrt(np.maximum(eig, 0) * 2 * np.log(2))
        angle = np.degrees(np.arctan2(v[1, 1], v[0, 1]))
        ax.add_patch(
            Ellipse(
                center, diam[1], diam[0], angle=angle, facecolor=col + '13', edgecolor=col, lw=1.65, zorder=2
            )
        )
        ax.scatter(
            *x.T, s=28, marker=mark, color=col, alpha=0.68, edgecolors='white', linewidths=0.5, zorder=3
        )
        ax.scatter(*center, s=150, marker=mark, color=col, edgecolors='white', linewidths=1.45, zorder=4)
    sidebar(fig, 'CPO', data)
    return 'CPO', fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--obnovi', action='store_true', help='Izračunaj sažetke iz svih 16 lokalnih Parquet tabela.'
    )
    parser.add_argument('--pdf', action='store_true', help='Napravi i lokalni PDF sa tri strane.')
    args = parser.parse_args()
    FOLDER.mkdir(parents=True, exist_ok=True)
    paths = [FOLDER / 'faze.csv', FOLDER / 'centri.csv']
    if args.obnovi or not all(path.exists() for path in paths):
        files = [OUT / 'obelezja' / f'putanje_AB{i:02d}.parquet' for i in range(6, 22)]
        p, c = summarize(files)
        check(p, c)
        for df, path in zip((p, c), paths):
            df.to_csv(path, index=False, float_format='%.8f')
    p, c = map(pd.read_csv, paths)
    check(p, c)
    print('Osobe:', c.subject.nunique(), 'Uzorci:', c.n.sum())
    figures = [*plot_phase(p, c), plot_center(c)]
    if args.pdf:
        pdf = ROOT / 'output/pdf/TPDS_KAT_CPO.pdf'
        pdf.parent.mkdir(parents=True, exist_ok=True)
        with plt.rc_context({'pdf.fonttype': 42}), PdfPages(
            pdf, metadata={'Title': 'TPDS, KAT i CPO | Pet načina hoda'}
        ) as pages:
            for _, fig in figures:
                pages.savefig(fig)
        print(pdf)
    for name, fig in figures:
        fig.savefig(FOLDER / f'{name}.png', dpi=195)
        plt.close(fig)
    print(FOLDER)


if __name__ == '__main__':
    main()
