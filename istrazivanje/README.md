# Zajednički eksperimenti

[Izveštaj](Rezultati/izvestaj.md) · [Analiza jednog snimka AB17](Rezultati/primer/izvestaj.md) · [Verzije i kontrolne sume koda](Rezultati/run.json)

Za čitanje su dovoljni Markdown, CSV i PNG fajlovi. Sirovi snimci, modeli, pojedinačne predikcije i nizovi normalizovanih ciklusa čuvaju se lokalno van Gita.

## Pokretanje

Komande se pokreću iz korena repozitorijuma. Pokretač koristi lokalno okruženje `.venv` ako postoji, inače sistemski Python 3. Na ovom računaru su zavisnosti i podaci već pripremljeni.

| Komanda | Rezultat |
|---|---|
| `./istrazivanje/pokreni.sh` | Sve zajedničke analize iz sirovih podataka, tabele, matrice, slike, model događaja i izveštaj u `istrazivanje/Rezultati`. |
| `./istrazivanje/pokreni.sh --out tmp/proba` | Odvojeno ponavljanje zajedničke analize. |
| `./istrazivanje/pokreni.sh --izvestaj` | Obnova izveštaja i slika iz CSV tabela, bez treninga. |
| `./istrazivanje/pokreni.sh --proveri` | Provera lokalnih predikcija, podela, matrica, događaja i ciklusa. |
| `./istrazivanje/pokreni.sh --sve` | Obnavlja i **zamenjuje i ranije modele i rezultate** oba projekta pa pokreće zajedničku analizu. Potrebni su AB06–AB21. Opcija `--out` menja samo lokaciju zajedničke analize. |
| `python3 -m unittest discover -s tests` | Testovi bez skupa podataka i modela. |

Ekvivalent pokretača u aktivnom Python okruženju je `python -m istrazivanje`. Za novu instalaciju koristi Python 3.13 i [zavisnosti](../requirements.txt). Na macOS-u XGBoost zahteva OpenMP. Pokretač može koristiti već instaliran Anaconda runtime. Ako ga nema, koristi `brew install libomp`.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

Za novu kopiju najpre [preuzmi parove imu i conditions](../README.md#podaci-i-obuka) za AB06–AB17. Za devet osoba AB06–AB14 dodaj podatke o silama i referentnim ciklusima. Ako su već dostupni, preuzimanje možeš preskočiti.

```bash
CAMARGO='https://www.dropbox.com/sh/lhurwcy0znonh56/AAAPmVdrxh7M6FW-UYHyPHyza?dl=0'
.venv/bin/python -m project_locoD.gait.download "$CAMARGO" AB06 AB07 AB08 AB09 AB10 AB11 AB12 AB13 AB14 --output Ispitanici/Obuka --modalities fp gcLeft gcRight
```

## Analiza jednog snimka

Profil `detaljno` traži tri IMU senzora na 200 Hz. Koristi lokalni `project_locoD/Modeli/full.joblib` iz osnovne obuke i `istrazivanje/Rezultati/modeli/dogadjaji.joblib` iz zajedničke obuke. Za novi računar oba modela dobijaš komandom sa opcijom `--sve`. Učitavaj samo pouzdane modele.

```bash
.venv/bin/python project_locoD/loco.py predict Ispitanici/Zavrsni_test/AB17/11_11_2018/levelground/imu/levelground_ccw_normal_01_01.mat --profile detaljno
```

Izveštaj se čuva u `project_locoD/Rezultati/Analize/detaljno/<snimak>/`. Tabela `windows.csv` sadrži i skor okreta. Tabela `dogadjaji.csv` vodi vremena za obe noge. Ključ `cycle` povezuje `ciklusi.csv` i `faze.csv`. Opcije `--events-model` i `--out` omogućavaju izdvojen model i direktorijum. Podrazumevani profil `history` i dalje spaja okrete sa ostalim aktivnostima. Za novi snimak nisu potrebni fp, gcLeft, gcRight ili conditions.

## Protokol

Svaka test osoba iz AB06–AB14 jednom je izdvojena u celosti. Model za primenu trenira se tek za zasebne snimke. Podaci AB15–AB17 služe za naknadnu proveru prelaza. Svi poređeni načini hoda imaju iste identifikatore probe, vremenske oznake i referentne klase. Tačnost pet klasa odnosi se na trenutke ustaljenog hoda. Proseci su po osobama, dok matrice sabiraju pojedinačne prozore. U tabelama su stope od 0 do 1. LW označava ravno, RA i RD uspon i silazak na rampi, SA i SD uspon i silazak na stepenicama.

- **Obeležja.** Za svaki spoljni krug ponovo učimo raspodele TPDS, KAT i CPO samo iz trening osoba. Svaki klasifikator koristi istih najviše 3.000 trening prozora po klasi i sve test prozore. Sedam kombinacija poredi se istim MLP-om. Na svih 15 skorova porede se MLP sa 25 neurona, SVM sa RBF jezgrom, ExtraTrees sa 100 stabala i XGBoost sa 80 iteracija, dubinom 5 i stopom učenja 0,1. SVM125 uključuje i 110 opisa putanja. Ovi rezultati su zasebni od personalizovanih modela iz [tri_obelezja](../tri_obelezja/README.md).
- **Senzori.** U svim postavkama koristimo [LocoD](../project_locoD/Rezultati/metodologija.md) i iste trening indekse unutar podele. U laboratorijskoj varijanti dodajemo maksimum, prosek, standardnu devijaciju i udeo uzoraka preko 20 N za zbir vertikalnih sila, kao i prosek i maksimum poslednjih 200 ms. Tabela na 1 kHz poravnava se po vremenu. Kod dve probe AB11 izostaje po jedan uzorak na ivici. Taj uzorak se preskače. Identitet ploče i njene koordinate se ne koriste. Ovo je poređenje senzora bez doslovne replikacije GRFPV.
- **Nagib.** Regresor ExtraTrees uči veličinu nagiba na rampama. Njegov brojčani izlaz se dodaje za sve načine hoda, bez korišćenja prave klase kao prekidača. Za trening osobu izostavljaju se i ona i spoljna test osoba. Za predikcije spoljne osobe regresor uči na ostalih osam. U [81 redu podele](Rezultati/nagib_podele.csv) navedene su obe uloge. Opisni interval za razliku tačnosti koristi 5.000 uparenih bootstrap uzoraka po osobama, uz seed 42. Trening skupovi se delimično preklapaju.
- **Prelazi.** Dva detektora koriste istu istoriju IMU signala. Oznake turn, turn1 i turn2 se u novom detektoru mapiraju na TURN. Za potvrdu su potrebne tri uzastopne odluke. Uparivanje početaka je vremensko, unutar probe, bez vraćanja vremena unazad. Tip prelaza dolazi iz referentne oznake za analizu greške. Tabele `okolina_tip.csv` i `prelazi_tip.csv` razdvajaju intervale i kašnjenja. `lazni.csv` daje ukupan broj, trajanje i prosečnu stopu po osobama. Sedam i osam stanja imaju različite ciljeve, pa se detektori porede po početku prelaza.
- **Ciklusi.** Referentni događaj je povratak procenta HeelStrike ili ToeOff sa 100 na 0 u gcLeft ili gcRight. Dva MLP-a uče iz istih IMU kanala. Koriste norme ubrzanja, norme ugaonih brzina i ose žiroskopa stopala iz najviše 0,8 s istorije. Jednosmerni filter od 18 Hz prethodi uzorkovanju na 50 Hz. Trening oznaka traje 80 ms od događaja. Uzlazni prelaz praga 0,5 pokreće detekciju, uz razmak od najmanje 320 ms između prijava iste vrste na istoj strani. Prihvatamo cikluse trajanja 0,4–2,5 s sa tačno jednim odizanjem između dva kontakta iste pete. Normalizaciju radimo tek po završetku ciklusa. Redovi `ciklusi.parquet` odgovaraju prvoj dimenziji niza `gyro` u `ciklusi.npz`. Slede tri kanala redom butina, potkolenica i stopalo, pa 101 tačka faze. Referentne tabele služe za obuku i proveru. Pri predikciji nema referentnih događaja.

[Poreklo i kontrolne sume](Rezultati/poreklo.csv) uključuju broj uzoraka posle proređivanja na 50 Hz u koloni `samples`. Podaci su iz studije [Camargo i sar.](https://doi.org/10.1016/j.jbiomech.2021.110320), preko [EPIC Lab](https://www.epic.gatech.edu/opensource-biomechanics-camargo-et-al/), pod licencom [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Analiza koristi filtriranje, izvode obeležja i učenje na označenim snimcima. Grupe obeležja prilagođene su prema [Liu i sar.](https://doi.org/10.3390/machines11020235).
