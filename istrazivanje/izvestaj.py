"""Tabele i slike za zajednički izveštaj. Potrebne su samo sačuvane CSV tabele."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from project_locoD.gait.report import count, num, pct

from .zajednicko import SEED

INK = "#17344e"
GREEN = "#007967"
BLUE = "#2d61ab"
RUST = "#b75024"
SENSORS = {
    "butina": "Butina",
    "potkolenica": "Potkolenica",
    "par": "Butina i potkolenica",
    "tri": "Butina, potkolenica i stopalo",
    "par_FP": "Butina, potkolenica i platforma sile",
}
MODELS = {"TPDS+KAT+CPO": "MLP", "SVM15": "SVM", "ExtraTrees": "ExtraTrees", "XGBoost": "XGBoost"}
SIDES = {"gcRight": "Desna", "gcLeft": "Leva"}
EVENTS = {"HeelStrike": "Kontakt pete", "ToeOff": "Odizanje prstiju"}


def paired(out):
    raw = pd.read_csv(out / "nagib_osobe.csv")
    table = raw.pivot(index="subject", columns="method", values="accuracy")
    delta = (table.B_IMU_nagib - table.A_IMU) * 100
    ids = np.random.default_rng(SEED).integers(0, len(delta), (5000, len(delta)))
    interval = np.quantile(delta.to_numpy()[ids].mean(axis=1), [0.025, 0.975])
    return delta, interval


def figures(out, sensors, delta, phases):
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.3), gridspec_kw={"width_ratios": [1.35, 1]})
    fig.subplots_adjust(left=0.23, right=0.96, wspace=0.40, bottom=0.2, top=0.79)
    left.set_title("Tačnost za pet načina hoda", loc="left", pad=16)
    values = sensors.accuracy.reindex(SENSORS) * 100
    y = np.arange(len(values))
    left.barh(y, values, height=0.54, color=[BLUE, BLUE, BLUE, GREEN, BLUE])
    left.set_yticks(y, labels=list(SENSORS.values()))
    left.set_xlim(0, 116)
    left.set_xticks([0, 25, 50, 75, 100])
    left.invert_yaxis()
    left.set_xlabel("Tačnost (%)")
    for i, value in enumerate(values):
        left.text(value + 1.4, i, num(value) + "%", va="center", weight="bold", color=INK)
    right.set_title("Uticaj nagiba na tačnost", loc="left", pad=16)
    right.barh(delta.index, delta, color=[GREEN if d >= 0 else RUST for d in delta], height=0.6)
    right.axvline(0, color=INK, lw=0.8)
    right.invert_yaxis()
    right.set_xlabel("Razlika B − A (procentni poeni)")
    for ax in (left, right):
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#e2e9ef")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6)
    fig.savefig(out / "poredjenje.png", dpi=155, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), sharey=True, layout="constrained")
    for side, ax in zip(SIDES, axes):
        rows = phases[phases.side == side]
        avg = rows.groupby("phase_pct")[["thigh", "shank", "foot"]].mean()
        ax.set_title(
            SIDES[side] + " noga  ·  " + count(rows[rows.phase_pct == 0].n.sum()) + " ciklusa", loc="left"
        )
        for col, label, c in zip(avg, ["Butina", "Potkolenica", "Stopalo"], [GREEN, BLUE, RUST]):
            ax.plot(avg.index, avg[col], label=label, color=c, linewidth=2.2)
        ax.set_xlabel("Faza od kontakta pete do sledećeg kontakta (%)")
        ax.set_xlim(0, 100)
        ax.set_ylim(bottom=0)
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", color="#e2e9ef")
        ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.17))
    axes[0].set_ylabel("Norma ugaone brzine (rad/s)")
    fig.savefig(out / "ciklusi.png", dpi=155, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)


def mode_table(frame, labels):
    lines = ["| Ulaz ili model | Tačnost | Balansirana tačnost | Makro F1 |", "|---|---:|---:|---:|"]
    for key, name in labels.items():
        r = frame.loc[key]
        lines.append(f"| {name} | {pct(r.accuracy)} | {pct(r.balanced_accuracy)} | {num(r.macro_f1, 3)} |")
    return lines


def report(out):
    def read(file):
        return pd.read_csv(out / (file + ".csv"), index_col=0)

    sensors, features, ab = map(read, ["senzori", "obelezja", "nagib"])
    full = features.loc["TPDS+KAT+CPO"]
    delta, (low, high) = paired(out)
    phases = pd.read_csv(out / "faze.csv")
    with plt.rc_context(
        {
            "text.color": INK,
            "axes.labelcolor": INK,
            "axes.titleweight": "bold",
            "axes.titlesize": 13,
            "font.size": 10,
            "xtick.color": INK,
            "ytick.color": INK,
        }
    ):
        figures(out, sensors, delta, phases)
    transitions = [("AB06–AB14 · LOSO", read("prelazi")), ("AB15–AB17 · provera", read("zavrsni/prelazi"))]
    a, b = ab.loc["A_IMU"], ab.loc["B_IMU_nagib"]
    lines = [
        "# Analiza hoda kod novih ispitanika",
        "",
        (
            f"Tačnost sa senzorom na butini iznosi **{pct(sensors.loc['butina'].accuracy)}**, a **{pct(sensors.loc['tri'].accuracy)}** "
            f"sa tri IMU senzora. Isti test obuhvata {count(full.windows)} odluka o ustaljenom hodu "
            f"iz {count(len(read('poreklo')))} proba. U svakom krugu jedna od devet osoba AB06–AB14 ostaje van obuke. "
            "Svaka osoba ima jednaku težinu u proseku. Izvorni snimci potiču iz skupa Camargo."
        ),
        "",
        "![Senzori i razlike po osobama](poredjenje.png)",
        "",
        "## 1. Položaj senzora",
        "",
        *mode_table(sensors, SENSORS),
        "",
        (
            "Isti MLP koristi poslednjih 1,2 s signala. Nova odluka stiže na svakih 100 ms. "
            "Platforma je laboratorijsko poređenje. Njen doprinos može zavisiti od rasporeda ploča i pokrivenosti podloge."
        ),
        "",
        "[Rezultati po osobi](senzori_osobe.csv) · [Matrice zabune](senzori_matrice.csv) · [Poreklo proba](poreklo.csv)",
        "",
        "## 2. Doprinos grupa obeležja",
        "",
        (
            "Za svaku kombinaciju koristimo istu malu neuronsku mrežu i iste trening prozore. "
            "Svaka grupa daje po pet skorova. Poređenje meri doprinos grupa skorova. Faza za KAT takođe potiče od butine."
        ),
        "",
        *mode_table(features, {key: key.replace("+", " + ") for key in features.index[:7]}),
        "",
        "### Klasifikatori sa istih 15 ulaza",
        "",
        *mode_table(features, MODELS),
        "",
        (
            f"Prošireni SVM sa 110 dodatnih opisa putanja postiže **{pct(features.loc['SVM125'].accuracy)}** "
            f"(makro F1 {num(features.loc['SVM125'].macro_f1, 3)}). To je zasebna provera sa 125 ulaza."
        ),
        "",
        "[Rezultati po osobi](obelezja_osobe.csv) · [Matrice zabune](obelezja_matrice.csv)",
        "",
        "## 3. Da li procena nagiba menja odluku?",
        "",
        *mode_table(
            ab,
            {
                "A_IMU": "A · Butina i konstantna nula",
                "B_IMU_nagib": "B · Butina i procenjena veličina nagiba",
            },
        ),
        "",
        f"Prosečna razlika B − A iznosi **{num(delta.mean())} procentnih poena**. "
        f"Rezultat raste kod {int((delta > 0).sum())} od {len(delta)} osoba. "
        f"Opisni 95% interval dobijen ponovnim izborom osoba iznosi od {num(low)} do {num(high)} poena. "
        + (
            "Interval obuhvata nulu, pa podaci ne potvrđuju dosledno poboljšanje." if low <= 0 <= high else ""
        ),
        "",
        "| Zamene u oba smera, svi prozori | A | B |",
        "|---|---:|---:|",
        f"| Ravno i silazak niz rampu | {count(a.lw_rd)} | {count(b.lw_rd)} |",
        f"| Uspon uz rampu i uz stepenice | {count(a.ra_sa)} | {count(b.ra_sa)} |",
        "",
        (
            "Nulta kolona drži ulaznu dimenziju i početne težine jednakim. Zbog nje se A razlikuje od osnovnog modela butine. "
            "Svaki regresor izostavlja i spoljnu test osobu i osobu kojoj daje obeležje za obuku klasifikatora."
        ),
        "",
        "[Podele regresora](nagib_podele.csv) · [Rezultati po osobi](nagib_osobe.csv) · [Matrice](nagib_matrice.csv)",
        "",
        "## 4. Okreti i prelazi",
        "",
        (
            "Polazni detektor svrstava okrete u OTHER. Novi detektor izdvaja TURN kao osmo stanje. "
            "F1 početka prelaza meri potvrdu u opsegu ±0,5 s. Kašnjenje se računa samo za uparene početke."
        ),
        "",
        "| Provera | Detektor | F1 prelaza | Lažni počeci/min | F1 okreta |",
        "|---|---|---:|---:|---:|",
    ]
    for name, table in transitions:
        for model in ("polazni", "TURN"):
            r = table.loc[model]
            turn = "—" if model == "polazni" else num(r.turn_f1, 3)
            lines.append(f"| {name} | {model} | {num(r.event_f1, 3)} | {num(r.false_per_min)} | {turn} |")
    change = transitions[-1][1].loc["TURN"] - transitions[-1][1].loc["polazni"]
    lines += [
        "",
        (
            "AB15–AB17 su ranije korišćeni za proveru LocoD-a. Ovo je naknadno poređenje bez prilagođavanja na tim osobama. "
            f"Razlika TURN u odnosu na polazni detektor iznosi {num(change.false_per_min)} lažnih prijava u minutu "
            f"i {num(change.event_f1, 3)} za F1 početka prelaza. Polazni detektor ostaje podrazumevan."
        ),
        "",
        "### Tačnost osam stanja u okolini prelaza",
        "",
        (
            "Proseci potpunih intervala oko referentnog događaja, uz jednaku težinu svakog intervala. "
            "Jedan prozor može pripadati okolini više događaja."
        ),
        "",
        "| Provera | Trajanje | Pre početka | Od početka | Posle kraja |",
        "|---|---:|---:|---:|---:|",
    ]
    for (label, _), file in zip(transitions, ["okolina", "zavrsni/okolina"]):
        times = pd.read_csv(out / (file + ".csv")).pivot(index="seconds", columns="span", values="mean")
        for duration, r in times.iterrows():
            lines.append(
                f"| {label} | {num(duration, 1)} s | {pct(r.pre_pocetka)} | {pct(r.od_pocetka)} | {pct(r.posle_kraja)} |"
            )
    for (label, _), prefix in zip(transitions, ["", "zavrsni/"]):
        lines += [
            "",
            (
                f"{label} · [Kašnjenja po tipu]({prefix}prelazi_tip.csv) · [Lažne prijave po aktivnosti]({prefix}lazni.csv) · "
                f"[Okolina po tipu]({prefix}okolina_tip.csv) · [Matrica]({prefix}stanja.csv) · [Po osobi]({prefix}prelazi_osobe.csv)"
            ),
        ]
    n = phases[phases.phase_pct == 0].n.sum()
    lines += [
        "",
        "## 5. Kontakt pete, odizanje prstiju i ciklusi",
        "",
        (
            f"Detektori su izdvojili **{count(n)} završenih ciklusa** sa jednim odizanjem prstiju između kontakata iste pete. "
            "Događaji se uparuju jedan prema jedan uz toleranciju ±150 ms. Greška vremena se odnosi na uparene događaje."
        ),
        "",
        "| Noga | Događaj | Upareno / referentno | F1 | MAE vremena |",
        "|---|---|---:|---:|---:|",
    ]
    for r in pd.read_csv(out / "dogadjaji.csv").itertuples():
        lines.append(
            f"| {SIDES[r.side]} | {EVENTS[r.event]} | {count(r.matched)} / {count(r.reference)} | {num(r.f1, 3)} | {num(r.mae_ms, 1)} ms |"
        )
    lines += [
        "",
        "![Normalizovane putanje](ciklusi.png)",
        "",
        (
            "Oba panela prikazuju iste IMU kanale, poravnate prema kontaktima različitih nogu. "
            "Prvo računamo prosek ciklusa svake osobe. Zatim svakoj osobi dajemo jednaku težinu. "
            "Ciklus se normalizuje tek kada je završen."
        ),
        "",
        "[Događaji po osobi](dogadjaji_osobe.csv) · [Primeri ciklusa](primer_ciklusa.csv) · [Faze](faze.csv)",
        "",
        "Rezultati opisuju laboratorijske snimke i ne potvrđuju bezbednost upravljanja protezom.",
    ]
    if (out / "primer/izvestaj.md").is_file():
        lines += ["", "[Primer analize snimka AB17](primer/izvestaj.md)"]
    (out / "izvestaj.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(out / "izvestaj.md")
