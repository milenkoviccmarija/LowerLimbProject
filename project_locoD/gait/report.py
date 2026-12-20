"""Human-readable reports built from saved test predictions."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .data import digest, discover, read_imu
from .metrics import summarize
from .plot import NAMES, benchmark_figure, trial_outputs

TITLES = {"baseline": "Butina · osnovna statistika i ExtraTrees", "thigh": "Butina · MLP",
          "pair": "Butina i potkolenica · MLP", "full": "Butina, potkolenica i stopalo · MLP",
          "offline": "Tri senzora · MLP, centrirani prozor"}


def num(v, places=2):
    return f"{v:.{places}f}".replace(".", ",")


def pct(v):
    return num(v*100) + "%"


def count(v):
    return f"{int(v):,}".replace(",", ".")


def trial_report(info, intervals, events, out):
    names = NAMES | {"TURN": "Okret"}
    warning = ("**Isti fajl je korišćen za obuku. Ovaj prikaz služi samo za demonstraciju.**"
               if info["exact_training_file"] else
               "Identičan fajl nije pronađen u obuci. To samo po sebi ne potvrđuje da je osoba nova.")
    lines = [f"# Analiza snimka {info['input']}", "", warning, "",
             f"Profil `{info['profile']}` koristi {'senzor na butini' if len(info['sensors']) == 1 else 'senzore na butini, potkolenici i stopalu'}. "
             f"Proveren je signal na 200 Hz. Broj uzoraka je {count(info['samples'])}. "
             f"Dobijeno je {count(info['windows'])} odluka na svakih 0,1 s posle početnih 1,2 s.",
             "", "![Vremenski prikaz](timeline.png)", "",
             "## Potvrđeni počeci prelaza", "",
             (", ".join(num(t, 3) + " s" for t in events) if len(events) else "Nema potvrđenih prelaza."),
             "", "Vreme je izraženo u sekundama prema satu senzora. Trougao označava treću uzastopnu "
             "odluku za prelaz. Kratki intervali mogu ostati bez potvrde.", "",
             "## Intervali", "", "| Od (s) | Do (s) | Odluka | Medijana nagiba |", "|---:|---:|---|---:|"]
    for row in intervals.itertuples():
        angle = "—" if pd.isna(row.median_slope_deg) else num(row.median_slope_deg) + "°"
        lines.append(f"| {num(row.start_s, 3)} | {num(row.end_s, 3)} | {names[row.state]} | {angle} |")
    lines += ["", "Nagib je pozitivan uz rampu, negativan niz rampu i po definiciji nula na ravnom. "
              "Za stepenice, ostale aktivnosti, prelaze i nesigurne odluke polje ostaje prazno. "
              "Sigurnost se odnosi na izbor između pet načina hoda, bez procene pouzdanosti detektora prelaza. "
              "Rezultat je namenjen istraživanju.", "",
              "[Odluke](windows.csv) · [Intervali](intervals.csv) · [Prelazi](transitions.csv) · [Poreklo](run.json)"]
    if info["profile"] == "detaljno":
        lines += ["", "## Ciklusi leve i desne noge", "",
                  "[Kontakti pete i odizanja prstiju](dogadjaji.csv) · [Ciklusi](ciklusi.csv) · "
                  "[Norme ugaonih brzina po fazi od 0 do 100%](faze.csv)", "",
                  "Oznake gcLeft i gcRight označavaju procenjenu stranu. Ciklus je dostupan tek "
                  "posle sledećeg kontakta pete iste noge. Skorovi okreta i prelaza nisu kalibrisani."]
    (out / "izvestaj.md").write_text("\n".join(lines) + "\n")


def example(out, roots, system, loso):
    details = out / "detalji"
    frame = pd.read_parquet(details / f"predictions_{system}.parquet")
    subject = sorted(frame.subject.unique())[-1]
    clips = sorted(frame.loc[(frame.subject == subject) & (frame.activity == "ramp"), "trial"].unique())
    clip = next((t for t in clips if "/ramp_3_l_" in t.lower()), clips[0])
    _, session, activity, stem = clip.split("/")
    path = discover(roots)[subject] / session / activity / "imu" / f"{stem}.mat"
    quality = pd.read_csv(details / "quality.csv")
    if quality.loc[quality.trial == clip, "imu_sha256"].item() != digest(path):
        raise ValueError("Example IMU differs from the evaluated file")
    pred = frame[frame.trial == clip]
    subtitle = "test na novoj osobi" if loso else "test na novom snimku"
    trial_outputs(read_imu(path), pred, f"{subject}   /   {stem}   ·   {subtitle}", out / "primer")
    return clip


def report(out, roots):
    details = out / "detalji"
    config = json.loads((details / "run.json").read_text())
    loso = config["protocol"] == "loso"
    system = "history" if config.get("history", loso) else "full"
    config["history"] = system == "history"
    config["transition_confirmation_windows"] = 3
    config["event_tolerance_s"] = 0.5
    config["report_code_sha256"] = {s: digest(Path(__file__).with_name(s)) for s in
                                    ["angles.py", "metrics.py", "plot.py", "context.py", "report.py"]}
    (details / "run.json").write_text(json.dumps(config, indent=2) + "\n")
    overall, folds, averages = summarize(details, config)
    benchmark_figure(out, config, folds, system)
    clip = example(out, roots, system, loso)
    audit = pd.read_csv(details / "quality.csv")
    valid = audit[audit.status == "ok"]
    main = averages.loc[system]
    pooled = overall.loc[system]
    title = "Test na novom ispitaniku" if loso else "Test na novom snimku iste osobe"
    unit = "ispitanika" if loso else "test grupa"
    protocol = ("U svakom krugu jedna osoba ostaje potpuno izvan obuke (LOSO)."
                if loso else "Pet grupa čine izvorni snimci iste osobe. Svi isečci istog izvora ostaju zajedno.")
    lines = [f"# Analiza hoda · {title}", "",
             f"Model ispravno bira jedan od pet načina hoda u **{pct(main.accuracy)}** slučajeva kada referentna oznaka "
             f"potvrđuje ustaljeni hod. Na celoj vremenskoj liniji, uključujući prelaze i ostale aktivnosti, "
             f"tačnost za sedam stanja iznosi **{pct(main.state_accuracy)}** pre uzdržavanja od odluke.", "",
             f"Analiza obuhvata {', '.join(config['subjects'])}, "
             f"{valid.recording.nunique()} izvornih snimaka i {count(len(valid))} proba. "
             f"Isključeno je {len(audit)-len(valid)} proba. Ukupno ima {count(pooled.n_total)} odluka, "
             f"od kojih {count(pooled.n_steady)} sa oznakom jednog od pet načina hoda.", "",
             f"{protocol} Proseci daju istu težinu svakom od {len(folds[folds.profile == system])} {unit}. "
             "U matricama su sabrani svi test prozori. Jedan prozor traje 1,2 s, a nova odluka stiže svakih 100 ms. "
             "Za ocenu se koristi oznaka u trenutku odluke. Raniji deo prozora može obuhvatiti prelaz.", "",
             "## Koliko senzora je potrebno", "",
             "| Ulaz i model | Tačnost | Balansirana tačnost | Makro F1 |",
             "|---|---:|---:|---:|"]
    for name, label in TITLES.items():
        row = averages.loc[name]
        lines.append(f"| {label} | {pct(row.accuracy)} | {pct(row.balanced_accuracy)} | {num(row.macro_f1,3)} |")
    lines += ["", "Poslednji red koristi 0,6 s budućeg signala. Ostali modeli koriste samo podatke dostupne "
              "do trenutka odluke. Goniometar, referentni ciklusi, naziv fajla, apsolutno vreme i oznake terena "
              "ne ulaze u model.", ""]
    if loso:
        ci = pd.read_csv(details / "subject_intervals.csv")
        a = ci[(ci.profile == "full") & (ci.metric == "accuracy")].iloc[0]
        gain = ci[(ci.profile == "full_minus_thigh") & (ci.metric == "accuracy")].iloc[0]
        lines += [f"Tri senzora daju prosečno **{num(gain['mean']*100)} procentnih poena** više od same butine "
                  f"(upareni 95% interval od {num(gain.low*100)} do {num(gain.high*100)} poena). "
                  f"Interval za tačnost sa tri senzora je {pct(a.low)} do {pct(a.high)}. "
                  "Intervali su opisni, iz 5.000 bootstrap ponavljanja po osobama. Mali broj ispitanika ograničava zaključak.", ""]
    lines += ["![Tačnost i greške](modes.png)", "",
              "LW označava ravno, RA i RD uspon i silazak na rampi, SA i SD uspon i silazak na stepenicama. "
              f"U oba smera LW i RD zamenjeni su u {count(pooled.lw_rd)} prozora, a RA i SA u {count(pooled.ra_sa)}.", "",
              "## Rezultati na test grupama", "",
              "| Test | Pet načina | Sedam stanja | F1 početka prelaza | MAE nagiba |",
              "|---|---:|---:|---:|---:|"]
    for r in folds[folds.profile == system].itertuples():
        lines.append(f"| {r.fold} | {pct(r.accuracy)} | {pct(r.state_accuracy)} | {num(r.event_f1,3)} | {num(r.mae_deg)}° |")
    lines += ["", "## Nagib i granice procene", "",
              f"Za svih {count(pooled.n_ramp)} prozora sa stvarnom oznakom rampe, greška veličine nagiba "
              f"iznosi **{num(main.mae_deg)}° MAE** i {num(main.rmse_deg)}° RMSE. "
              f"Stalna procena medijanom iz obuke daje {num(main.median_mae_deg)}° MAE. "
              f"Kada se zahteva i predviđeni smer, sistem prijavljuje rampu na {pct(main.ramp_coverage)} "
              f"stvarnih prozora rampe, sa greškom od {num(main.signed_mae_deg)}° za te odluke. "
              "Za hod po ravnom izlaz je po definiciji 0°. Za stepenice nema procene nagiba.", ""]
    if loso:
        angle = pd.read_csv(details / "unseen_angles.csv")
        errors = angle.groupby("omitted_deg").mae_deg.mean()
        interior = angle.loc[~angle.outside_range, "mae_deg"].mean()
        lines += ["### Nova osoba i nov nagib istovremeno", "",
                  f"U dodatnom testu iz obuke su istovremeno izostavljeni jedna osoba i jedan nagib u oba smera. "
                  f"Prosek greške za unutrašnje nagibe je {num(interior)}°. Na krajevima opsega raste na "
                  f"{num(errors.iloc[0])}° za {num(errors.index[0],1)}° i {num(errors.iloc[-1])}° za {num(errors.index[-1],1)}°. "
                  "Stabla ne mogu pouzdano da procene vrednosti van raspona koji su videla. "
                  "Ovaj eksperiment meri interpolaciju i ekstrapolaciju. Regresor ne menja izbor klase, pa ovi rezultati "
                  "ne potvrđuju da regresija smanjuje zamene klasa.", "",
                  "[Svaka kombinacija osobe i izostavljenog nagiba](detalji/unseen_angles.csv)", ""]
    lines += ["## Prelazi i nesigurnost", "",
              "TRANS obuhvata intervale promene označene u izvornom skupu. OTHER objedinjuje oznake idle, "
              "stajanje i okrete. Detekcija meri početak bilo kog takvog prelaza, nezavisno od smera. "
              "Početak se povezuje sa najviše jednom referentnom oznakom u opsegu ±0,5 s. "
              "Prelaz zatečen u prvom prozoru nema vidljiv početak.", ""]
    if system == "history":
        base = averages.loc["full"]
        lines += [f"Za vremensku liniju izabran je model sa istorijom kratkih prozora. U odnosu na osnovni "
                  f"detektor sa tri senzora F1 raste sa {num(base.event_f1,3)} na {num(main.event_f1,3)}, "
                  f"a broj lažnih prijava sa {num(base.false_per_min)} na {num(main.false_per_min)} u minutu. "
                  "Izbor je istraživački i oslanja se na ovo poređenje. U ovom poređenju svaka osoba jednom služi za testiranje.", ""]
    lines += [f"Potvrda posle tri uzastopne odluke menja F1 sa {num(main.raw_event_f1,3)} na **{num(main.event_f1,3)}** "
              f"i broj lažnih prijava sa {num(main.raw_false_per_min)} na {num(main.false_per_min)} u minutu. "
              f"Medijana kašnjenja za sve uparene početke je {num(pooled.median_delay_s)} s. "
              f"Broj uparenih početaka je {count(pooled.matched_events)} od {count(pooled.n_events)}. "
              "Ovaj pokazatelj ne uključuje vreme izvršavanja na uređaju.", "",
              f"Na pet ustaljenih klasa, uz prag 0,75, zadržano je {pct(main.coverage)} odluka "
              f"sa tačnošću {pct(main.selective_accuracy)}. Na celoj liniji oznaka UNKNOWN se pojavljuje "
              f"u {pct(main.unknown_rate)} odluka. Ako se svaka takva odluka računa kao greška, "
              f"tačnost je {pct(main.decision_accuracy)}. Sigurnost izbora klase ne meri pouzdanost detektora prelaza.", "",
              "![Nagib i prelazi](terrain.png)", "",
              "## Primer iz test skupa", "", f"Snimak `{clip}` nije učestvovao u obuci za prikazane odluke. "
              "Prva traka prikazuje oznake, a druga odluke. Trouglovi označavaju potvrđene početke prelaza.", "",
              "![Primer](primer/timeline.png)", "",
              "[Odluke](primer/windows.csv) · [Intervali](primer/intervals.csv) · [Prelazi](primer/transitions.csv)", "",
              "## Ponovljivost i primena", "",
              "Rezultati važe za snimljene laboratorijske uslove i raspored senzora iz skupa Camargo. "
              "Traka za trčanje nije uključena. Prozori se preklapaju. Ovo je istraživačka analiza bez validacije "
              "za upravljanje protezom ili kliničku upotrebu.", "",
              "[Kvalitet podataka](detalji/quality.csv) · [Podela izvora](detalji/splits_full.csv) · [Sve metrike](detalji/by_fold.csv) · "
              "[Nagibi](detalji/by_slope.csv) · [Kalibracija](detalji/reliability.csv) · [Parametri](detalji/run.json)", "",
              "Podaci su iz [Camargo i saradnici, Journal of Biomechanics, 2021](https://doi.org/10.1016/j.jbiomech.2021.110320), "
              "[Georgia Tech EPIC Lab](https://www.epic.gatech.edu/opensource-biomechanics-camargo-et-al/). "
              "Analiza koristi izdvojene IMU tabele i oznake iz [skupa Camargo](https://doi.org/10.17632/fcgm3chfff.1) "
              "pod licencom [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)."]
    (out / "izvestaj.md").write_text("\n".join(lines) + "\n")
    print(out / "izvestaj.md")
