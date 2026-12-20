# Intelligent Prosthetic Knee

Projekat iz inercijalnih senzora na nozi prepoznaje **hod po ravnom, uspon i silazak na rampi i stepenicama**. Procenjuje i nagib rampe, početak prelaza, okretanje, kontakt pete i odizanje prstiju. Istraživanje koristi laboratorijske snimke skupa Camargo. Upravljanje protezom nije ispitano.

**[Zajednički rezultati](istrazivanje/Rezultati/izvestaj.md)** · [Primer analize AB17](istrazivanje/Rezultati/primer/izvestaj.md) · [Pregled 388 proba](project_locoD/Rezultati/Zavrsni_test/pregled.html) · [Metodologija](istrazivanje/README.md#protokol)

Za pregled tabela i grafikona nije potrebna obuka modela. Sirovi snimci, obučeni modeli i privatni PDF izveštaji ostaju van Gita.

## Kako čitati rezultate

Glavni eksperiment je **LOSO** (*leave-one-subject-out*). U svakoj od devet podela model uči na osam osoba, a testira se na devetoj. Ispitanici AB06–AB14 daju 1.236 proba i 191.109 odluka. Za 69.540 odluka postoji referentna oznaka jednog od pet načina hoda. Svaka osoba ima jednaku težinu u proseku.

| Šta se meri | Samo butina | Butina, potkolenica i stopalo |
|---|---:|---:|
| Tačnost za pet načina ustaljenog hoda | 85,97% | **96,22%** |
| Tačnost na celoj vremenskoj liniji sa sedam stanja | 74,96% | 81,36% |
| Srednja apsolutna greška veličine nagiba na rampama | 2,13° | 1,26° |
| F1 za početak prelaza uz toleranciju ±0,5 s | 0,596 | 0,664 |

Tabela prikazuje profile `thigh` i `history` iz [tabele proseka po ispitanicima](project_locoD/Rezultati/LOSO/detalji/mean_fold.csv). Sedam stanja uključuje prelaze i ostale aktivnosti. Kada se i uzdržavanje od odluke (`UNKNOWN`) računa kao greška, tačnost sistema sa tri senzora na celoj liniji je 80,21%.

![Tačnost po postavkama senzora i uticaj procene nagiba na klasifikaciju](istrazivanje/Rezultati/poredjenje.png)

- **Senzori.** Butina i potkolenica daju 90,91%. Dodavanje platforme sile daje 91,69%, a senzora na stopalu 96,22%. [Svih pet postavki](istrazivanje/Rezultati/senzori.csv)
- **Nagib.** U kontrolisanom poređenju modela sa senzorom na butini dodatna procena nagiba menja tačnost sa 86,62% na 87,13%. Dobitak se javlja kod četiri od devet osoba. [A/B provera](istrazivanje/Rezultati/nagib_osobe.csv)
- **Okreti.** Na izdvojenim AB15–AB17 novi detektor sa klasom `TURN` daje manje lažnih početaka prelaza po minutu (4,87 prema 5,45) i niži F1 (0,696 prema 0,710). Podrazumevani profil ostaje `history`. [Poređenje detektora](istrazivanje/Rezultati/zavrsni/prelazi.csv)
- **Ciklusi.** Detektori su izdvojili 25.788 završenih ciklusa. [Putanje na 0–100% ciklusa](istrazivanje/Rezultati/ciklusi.png) · [Greška vremena i F1 po nozi](istrazivanje/Rezultati/dogadjaji.csv)

## Pokretanje

U VS Code-u otvori **Terminal → New Terminal** u korenu projekta. Za prvu instalaciju pogledaj [pripremu okruženja](#nova-instalacija) i [preuzimanje podataka](#podaci-i-obuka). Ako su podaci i modeli već pripremljeni, počni proverom ili [analizom jednog snimka](#analiza-jednog-snimka).

| Želim da… | Komanda |
|---|---|
| Obnovim slike i Markdown iz CSV tabela, bez treninga | `./istrazivanje/pokreni.sh --izvestaj` |
| Proverim lokalne predikcije, podele i cikluse | `./istrazivanje/pokreni.sh --proveri` |
| Pokrenem sve automatske testove bez snimaka i modela | `.venv/bin/python -m unittest discover -s tests -v` |
| Ponovim zajedničke eksperimente u posebnom folderu | `./istrazivanje/pokreni.sh --out tmp/proba` |
| Obnovim zajedničke rezultate iz sirovih snimaka | `./istrazivanje/pokreni.sh` |
| Ponovo obučim oba ranija sistema i pokrenem zajedničke eksperimente | `./istrazivanje/pokreni.sh --sve` |

> **Opcija `--sve` zamenjuje ranije modele i rezultate oba projekta.** Potrebni su AB06–AB21. Opcija `--out` menja samo odredište zajedničkih rezultata. Komanda `--izvestaj` obnavlja Markdown i PNG, dok PDF ostaje zaseban dokument.

### Analiza jednog snimka

Za novi snimak dovoljni su IMU podaci na 200 Hz i lokalno obučeni modeli. Primer koristi tri senzora i profil `detaljno`. Potrebni su `project_locoD/Modeli/full.joblib` i `istrazivanje/Rezultati/modeli/dogadjaji.joblib`.

```bash
.venv/bin/python project_locoD/loco.py predict \
  Ispitanici/Zavrsni_test/AB17/11_11_2018/levelground/imu/levelground_ccw_normal_01_01.mat \
  --profile detaljno --out tmp/primer_AB17
```

Otvori `tmp/primer_AB17/izvestaj.md` ili [sačuvani primer](istrazivanje/Rezultati/primer/izvestaj.md). Za ovaj snimak očekuj **196 odluka, dva potvrđena početka prelaza i 17 ciklusa**. U VS Code-u na Macu pritisni **Cmd + Shift + V** za pregled Markdown dokumenta. Za pregled svih proba otvori `project_locoD/Rezultati/Zavrsni_test/pregled.html` lokalno u pregledaču.

| Profil | Ulaz i izlaz |
|---|---|
| `thigh` | Samo butina. Način hoda, prelazi, nagib rampe i sigurnost odluke. |
| `full` | Tri senzora. Detektor koristi trenutni prozor i prozor od pre 0,8 s. |
| `history` | Podrazumevani profil sa tri senzora i istorijom kratkih prozora. |
| `detaljno` | Tri senzora, zasebna klasa za okret i CSV tabele događaja i ciklusa obe noge. |

### Nova instalacija

Koristi Python 3.13. Pokretač automatski bira `.venv` kada postoji. Na macOS-u je za XGBoost potreban OpenMP. Ako nije dostupan, instaliraj ga komandom `brew install libomp`.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m unittest discover -s tests
```

## Podaci i obuka

[Spisak ispitanika](Ispitanici/spisak.csv) prikazuje broj proba po osobi. Svaka proba za `levelground`, `ramp` ili `stair` ima istoimene fajlove u `imu` i `conditions`. Za zajedničku analizu potrebni su još `fp`, `gcLeft` i `gcRight` na AB06–AB14.

<details>
<summary>Preuzimanje podataka za novu kopiju projekta</summary>

```bash
CAMARGO='https://www.dropbox.com/sh/lhurwcy0znonh56/AAAPmVdrxh7M6FW-UYHyPHyza?dl=0'
.venv/bin/python -m project_locoD.gait.download "$CAMARGO" \
  AB06 AB07 AB08 AB09 AB10 AB11 AB12 AB13 AB14 \
  --output Ispitanici/Obuka --modalities imu conditions fp gcLeft gcRight
.venv/bin/python -m project_locoD.gait.download "$CAMARGO" \
  AB15 AB16 AB17 --output Ispitanici/Zavrsni_test
.venv/bin/python -m project_locoD.gait.download "$CAMARGO" \
  AB18 AB19 AB20 AB21 --output Ispitanici/Dodatni
```

Za zajedničke eksperimente dovoljne su prve dve grupe. Za režim `--sve` potrebne su sve tri. Za analizu novih snimaka koristi samo pouzdane lokalne Joblib modele.

</details>

## Gde se nalazi koji deo

| Deo | Šta obuhvata |
|---|---|
| [LocoD](project_locoD/README.md) | Filtriranje, klasifikacija, regresija nagiba, sigurnost i vremenska linija. [Metodologija](project_locoD/Rezultati/metodologija.md) |
| [Tri grupe obeležja](tri_obelezja/README.md) | Fazna putanja butine (TPDS), promena ugla kolena (KAT) i pomeraj centra putanje (CPO). [Dijagrami](tri_obelezja/Rezultati/README.md#dijagrami-obeležja) |
| [Zajednički eksperimenti](istrazivanje/README.md) | Sedam kombinacija obeležja, MLP, SVM, ExtraTrees i XGBoost, senzori, nagib, prelazi i ciklusi. [Rezultati po modelu](istrazivanje/Rezultati/obelezja.csv) |
| [Testovi](tests/) | Razdvajanje osoba, kauzalnost, vremenske ose, detekcija događaja i normalizacija. |

Za pregled pojedinačnih dijagrama otvori [TPDS](tri_obelezja/Rezultati/dijagrami/TPDS.png), [KAT](tri_obelezja/Rezultati/dijagrami/KAT.png) ili [CPO](tri_obelezja/Rezultati/dijagrami/CPO.png). Za [ponovno crtanje](tri_obelezja/README.md#crtanje-dijagrama) dovoljne su dve CSV tabele iz repozitorijuma.

### Ostale provere

Na [prvobitnom testu AB15–AB17](project_locoD/Rezultati/Zavrsni_test/izvestaj.md) LocoD ima 98,17% tačnosti za ustaljeni hod i 84,24% za svih sedam stanja. U [poređenju na AB15–AB21](tri_obelezja/Rezultati/prosek.csv) oba sistema ocenjena su na istih 51.738 odluka. LocoD postiže 95,08%, a SVM sa 125 ulaza 81,45%. Rezultat od 96,47% za lični SVM odnosi se na nove snimke već poznatih osoba.

U [naknadnoj proveri orijentacije senzora](tri_obelezja/Rezultati/kalibracija.csv) promena ose uticala je samo na AB21. Posle izostavljanja snimaka za kalibraciju ostalo je 50.217 odluka. Na tom podskupu prosečna tačnost SVM-a porasla je sa 81,60% na 90,76%. Pravilo je uvedeno posle pregleda rezultata.

## Poreklo podataka

Snimci su iz skupa [Camargo i sar.](https://doi.org/10.1016/j.jbiomech.2021.110320) koji objavljuje [EPIC Lab](https://www.epic.gatech.edu/opensource-biomechanics-camargo-et-al/). [Prvi](https://doi.org/10.17632/fcgm3chfff.1) i [drugi deo](https://doi.org/10.17632/k9kvm5tn3f.1) dostupni su pod licencom [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). U projektu su signali filtrirani, grupisani po prozorima i pretvoreni u obeležja. Metoda sa dva senzora prilagođena je prema radu [Liu i sar. (2023)](https://doi.org/10.3390/machines11020235).
