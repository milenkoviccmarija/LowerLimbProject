"""Static research figures and one-trial analysis, with Serbian captions."""
import os
import tempfile

os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "locod-mpl"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from .data import MODES, HOP, HZ, channels
from .metrics import confirmed_onsets, segments
from .model import THRESHOLD

INK, BLUE, TEAL, CORAL = "#163047", "#255b92", "#027b74", "#c44b38"
NAMES = {"LW": "Ravno", "RA": "Uz rampu", "RD": "Niz rampu", "SA": "Uz stepenice",
         "SD": "Niz stepenice", "TRANS": "Prelaz", "OTHER": "Ostalo", "UNKNOWN": "Nesigurno"}
COLORS = dict(zip(NAMES, ["#587ca5", "#08877c", "#e8924c", "#444787",
                          "#b84358", "#ffd46a", "#d9e0e8", "#474f5c"]))
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.spines.left": False, "axes.edgecolor": "#a6b5c3"})


def save(fig, dest):
    fig.savefig(dest, dpi=155, facecolor="white", bbox_inches="tight", pad_inches=.24)
    plt.close(fig)


def timeline(frame, pred, title, dest):
    time = pred.time_s.to_numpy()
    refer = "truth" in pred
    colors = COLORS | ({"TURN": "#8e5795"} if "turn_score" in pred else {})
    names = NAMES | {"TURN": "Okret"}
    fig, axes = plt.subplots(4, 1, figsize=(12, 7), sharex=True,
                             gridspec_kw={"height_ratios": [1.15, 0.85, 1.3, 1.1], "hspace": .36})
    fig.suptitle(title, x=.125, y=.99, ha="left", fontsize=16, fontweight="bold")
    fig.legend(handles=[Patch(color=c, label=names[k]) for k, c in colors.items()],
               ncol=len(colors), loc="upper left", bbox_to_anchor=(.116, .95), frameon=False,
               fontsize=9, handlelength=1.2, columnspacing=1 if len(colors)>8 else 1.4)
    gyro = frame[channels("thigh")[3:]].to_numpy()
    axes[0].plot(frame.time_s, np.linalg.norm(gyro, axis=1), color=BLUE, lw=1)
    axes[0].set_ylabel("Butina\n‖žiroskop‖", rotation=0, ha="right", va="center", labelpad=16)
    axes[0].axvspan(frame.time_s.iloc[0], time[0], color="#e7ebef")
    series = ["truth", "decision"] if refer else ["decision"]
    codes = np.array([[list(colors).index(k) for k in pred[s]] for s in series])
    axes[1].imshow(codes, cmap=ListedColormap(list(colors.values())), vmin=0, vmax=len(colors)-1,
                   extent=[time[0], time[-1]+HOP/HZ, len(series)-.5, -.5], aspect="auto",
                   interpolation="nearest")
    axes[1].set_yticks(np.arange(len(series)), ["Oznaka", "Odluka"] if refer else ["Odluka"])
    axes[1].spines["bottom"].set_visible(False)
    if refer:
        axes[2].step(time, pred.slope_true, where="post", color=INK, ls="--", lw=1.4, label="Zadati nagib")
    axes[2].plot(time, pred.slope_deg, ".-", color=TEAL, markersize=4, lw=1.5, label="Procena")
    axes[2].set_ylabel("Nagib (°)", rotation=0, ha="right", va="center", labelpad=14)
    axes[2].set_ylim(-21, 21)
    axes[2].legend(loc="upper right", ncol=2, fontsize=8, frameon=False)
    active = pred.phase == "ACTIVE"
    axes[3].plot(time, pred.mode_confidence.where(active), ".-", color=BLUE, ms=3, label="Sigurnost za način hoda")
    axes[3].plot(time, pred.transition_score, color=CORAL, lw=1, label="Skor prelaza")
    axes[3].axhline(THRESHOLD, color=INK, lw=1, ls=":", label=f"Prag {THRESHOLD:.2f}")
    for t in confirmed_onsets(time, pred.state):
        axes[3].axvline(t, ymin=0, ymax=.95, color=CORAL, ls=":", lw=1.2)
        axes[3].plot(t, 1.05, marker="v", color=CORAL, ms=6)
    axes[3].plot([], [], "v", color=CORAL, label="Potvrđen početak prelaza")
    axes[3].set_ylabel("Skor", rotation=0, ha="right", va="center", labelpad=16)
    axes[3].set_ylim(-.03, 1.15)
    axes[3].set_xlabel("Vreme u izvornom snimku (s)")
    axes[3].legend(loc="upper center", ncol=4, bbox_to_anchor=(.5, -.42), frameon=False, fontsize=9)
    axes[3].set_xlim(frame.time_s.iloc[0], time[-1]+HOP/HZ)
    for ax in axes[[0, 2, 3]]:
        ax.grid(axis="y", color="#e3e9ee")
        ax.set_axisbelow(True)
    save(fig, dest)


def trial_outputs(frame, pred, title, out):
    out.mkdir(parents=True, exist_ok=True)
    pred.to_csv(out / "windows.csv", index=False, float_format="%.6f")
    intervals = segments(pred.time_s, pred.decision)
    intervals["end_s"] = intervals.end_s.clip(upper=frame.time_s.iloc[-1] + 1/HZ)
    groups = pred.decision.ne(pred.decision.shift()).fillna(True).cumsum()
    intervals["median_slope_deg"] = pred.groupby(groups).slope_deg.median().to_numpy()
    intervals.to_csv(out / "intervals.csv", index=False, float_format="%.3f")
    events = confirmed_onsets(pred.time_s, pred.state)
    pd.DataFrame({"confirmed_at_s": events}).to_csv(out / "transitions.csv", index=False, float_format="%.3f")
    timeline(frame, pred, title, out / "timeline.png")
    return intervals, events


def benchmark_figure(out, config, folds, system):
    loso = config["protocol"] == "loso"
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5), gridspec_kw={"wspace": .34})
    fig.suptitle("Prepoznavanje pet načina hoda", x=.125, y=1.04, ha="left", fontsize=17, weight="bold")
    left.set_title("Tačnost po ispitaniku" if loso else "Tačnost po test grupi", loc="left", pad=16)
    modes = [("thigh", "Butina", "#899fb6"), ("pair", "+ potkolenica", BLUE), ("full", "+ stopalo", TEAL)]
    for name, label, color in modes:
        g = folds[folds.profile == name]
        if len(g):
            left.plot(np.arange(len(g)), g.accuracy * 100, "o-", color=color, ms=5, label=label)
    keys = folds.fold.unique()
    left.set_xticks(np.arange(len(keys)), keys, rotation=30 if loso else 0)
    left.set_ylim(min(95, int(folds[folds.profile != "baseline"].accuracy.min()*10)*10-5), 102)
    left.set_ylabel("Tačnost (%)")
    left.grid(axis="y", color="#e1e8ee")
    left.legend(frameon=False, loc="upper center", bbox_to_anchor=(.5, -.17), ncol=3, fontsize=8)
    matrix = pd.read_csv(out / "detalji" / "confusion_full.csv", index_col=0).to_numpy()
    pct = 100 * matrix / np.maximum(1, matrix.sum(axis=1, keepdims=True))
    right.set_title("Tri senzora · procenat po stvarnoj klasi", loc="left", pad=16)
    right.imshow(pct, cmap=LinearSegmentedColormap.from_list("bluegreen", ["#eef4f8", TEAL]), vmin=0, vmax=100)
    for i, j in np.ndindex(pct.shape):
        right.text(j, i, f"{pct[i, j]:.1f}", ha="center", va="center",
                   color="white" if pct[i, j] > 50 else INK)
    right.set_xticks(range(5), MODES)
    right.set_yticks(range(5), MODES)
    right.set_xlabel("Predikcija")
    right.set_ylabel("Oznaka")
    save(fig, out / "modes.png")

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12, 4.7), gridspec_kw={"wspace": .28})
    fig.suptitle("Nagib rampe i početak prelaza", x=.125, y=1.05, ha="left", fontsize=17, weight="bold")
    by_angle = pd.read_csv(out / "detalji" / "by_slope.csv")
    for k, label, color in [("thigh", "Butina", BLUE), ("full", "Tri senzora", TEAL)]:
        d = by_angle[by_angle.profile == k]
        if len(d):
            ax.plot(d.slope_deg, d.mae_deg, "o-", label=label, color=color)
    ax.set_title("Greška procene veličine nagiba", loc="left", pad=16)
    ax.set_xlabel("Zadati nagib sa smerom (°)")
    ax.set_ylabel("Srednja apsolutna greška (°)")
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False)
    g = folds[folds.profile == system]
    x = np.arange(len(g))
    bx.bar(x-.18, g.raw_false_per_min, width=.36, color="#b8cad6", label="Bez potvrde")
    bx.bar(x+.18, g.false_per_min, width=.36, color=TEAL, label="Tri uzastopne odluke")
    bx.set_xticks(x, g.fold, rotation=30 if loso else 0)
    bx.set_title("Lažne prijave početka prelaza", loc="left", pad=16)
    bx.set_ylabel("Broj u minutu")
    bx.legend(frameon=False, fontsize=9)
    bx.set_ylim(top=max(g.raw_false_per_min.max()*1.27, 1))
    for chart in [ax, bx]:
        chart.grid(axis="y", color="#e1e8ee")
        chart.set_axisbelow(True)
    save(fig, out / "terrain.png")
