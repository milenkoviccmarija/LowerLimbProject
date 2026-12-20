# LocoD sa dve IMU jedinice

[Zajednički LOSO eksperiment](../istrazivanje/Rezultati/izvestaj.md) poredi svih sedam kombinacija grupa TPDS, KAT i CPO na devet osoba, kao i MLP, SVM, ExtraTrees i XGBoost na istim ulazima. [Pokretanje i metodologija](../istrazivanje/README.md).

[Pregled oba projekta](../README.md) · [Rezultati](Rezultati/prosek.csv) · [Primer 125 ulaza](Rezultati/primer_125_AB17.csv) · [Matrice zabune](Rezultati/detalji)

Novi modul koristi senzore na butini i potkolenici. Izostavljeni su GRFPV, senzor stopala i detektor stajanja. Predikcije imaju smisla samo za aktivni hod. LW je ravno, SA i SD su uspon i silazak na stepenicama, a RA i RD uspon i silazak na rampi. Ovaj modul ne upravlja protezom.

## Šta otvoriti

U direktorijumu `tri_obelezja/Rezultati` nalaze se sledeći rezultati.

| Fajl | Šta prikazuje |
|---|---|
| [Dijagrami TPDS, KAT i CPO](Rezultati/README.md#dijagrami-obeležja) | Poređenje pet načina hoda sa prosekom za svaku od 16 osoba. |
| `prosek.csv`, `ispitanici.csv` | Tačnost, balansiranu tačnost, makro F1, pokrivenost i odziv po klasi. U proseku svaka osoba ima istu težinu. |
| `smerovi.csv`, `rampe.csv` | Zamene smera i greške na pojedinim nagibima. Kolone sa sufiksom pct daju procente, ostale stope su od 0 do 1. |
| `kalibracija.csv` | Naknadnu proveru izbora ose po jednom izdvojenom snimku za svaku osobu. |
| `provere.csv`, `podele.csv` | Poreklo, SHA-256 i broj uzoraka svake probe, kao i test deo za izvorni snimak. |
| `primer_AB17.csv` | Stvarne oznake i odluke zajedničkog modela u 44 trenutka ustaljenog hoda. |
| `primer_125_AB17.csv` | Ulaze ličnog modela za istu probu u test delu. Prvih pet kolona su metapodaci. |
| `primer/ramp_3_l_01_01/` | Ulaze i odluke za svaki trenutak, uključujući neocenjene intervale, i putanje na 100 Hz. |
| `obelezja/putanje_ABxx.parquet` | Normalizovani ugao i brzinu butine, ugao kolena, pomeraj centra i fazu na 100 Hz. |
| `obelezja/ulazi_ABxx.parquet` | 15 grupnih skorova i 110 opisa putanja na 10 Hz. Kolone trial, sample, time_s, fold i truth nisu ulazi. |
| `detalji/licni_ABxx.parquet` | Test odluke po osobi, uključujući 15 skorova iz raspodela naučenih samo na preostalim snimcima te osobe. |
| `detalji/novi_ABxx.parquet` | Test odluke zajedničkog modela obučenog na AB06 do AB14. |
| `modeli/` | Zajednički i lični modeli. Lični modeli su na kraju obučeni na svim snimcima te osobe za buduće probe. |

## Rezultati i ograničenja

Na 16 osoba i 121.278 odluka u petostrukoj proveri po izvornim snimcima, neuronska mreža sa 15 ulaza daje 88,30%, SVM sa 15 ulaza 89,62%, a SVM sa proširenim opisom iste tri grupe 96,47%. Na sedam potpuno novih osoba prošireni model daje 81,45%, a originalni LocoD 95,08% na istih 51.738 odluka. Rezultat 90,76% odnosi se samo na naknadni eksperiment posle izdvajanja kalibracionih snimaka. Na istom podskupu pre kalibracije rezultat je 81,60%.

U radu je izmereno 99,16% za personalizovani klasifikator. Pojedine zamene smera su ovde ređe, ali skupovi podataka, oprema i režimi snimanja se razlikuju. Nema zaključka o ukupnoj nadmoći. Podaci su iz laboratorije. Provera van laboratorije i rad na korisnicima proteze nisu obuhvaćeni.

## Pokretanje

Komande se pokreću iz korena projekta sa Python-om 3.13. Testovi i dijagrami rade bez snimaka i modela. Za predikciju su potrebni IMU snimak na 200 Hz i lokalno obučen model. U novoj kopiji repozitorijuma prvo [pripremi podatke i obuči model](#ponavljanje-analize). Koristi samo pouzdane Joblib fajlove.

```bash
python3 -m pip install -r requirements.txt
python3 -m unittest discover -s tests
python3 -m tri_obelezja.predikcija Ispitanici/Zavrsni_test/AB17/11_11_2018/ramp/imu/ramp_3_l_01_01.mat
```

Za novi snimak poznate osobe može se dodati `--model AB17` i drugi izlazni direktorijum preko `--out`. Kolona ann je klasa neuronske mreže, confidence je njen najveći izlaz, svm je odluka proširenog modela, a svm15 se daje za lične modele. Primenom sačuvanog ličnog modela na već viđene probe ne mogu se dobiti merodavni rezultati. Za njih su merodavne sačuvane test odluke.

Nove predikcije se podrazumevano čuvaju u `tri_obelezja/Rezultati/Analize/<model>/<naziv_snimka>/`, van Gita. Sačuvani primer AB17 u folderu `primer/` ostaje nepromenjen. Ako različite probe imaju isti naziv, navedi zaseban direktorijum preko `--out`.

Naknadna provera koristi zasebnu probu za izbor ose pre primene zajedničkog modela.

```bash
python3 -m tri_obelezja.predikcija Ispitanici/Dodatni/AB21/01_27_2019/ramp/imu/ramp_1_l_01_01.mat --kalibracija Ispitanici/Dodatni/AB21/01_27_2019/levelground/imu/levelground_ccw_fast_01_01.mat --out tri_obelezja/Rezultati/primer_AB21
```

## Crtanje dijagrama

Iz korena projekta pokreni sledeću komandu. Ona čita sačuvane proseke iz tabela `faze.csv` i `centri.csv` i pravi tri PNG slike u [folderu dijagrama](Rezultati/dijagrami/). Za ovaj korak dovoljni su CSV fajlovi.

```bash
python3 -m tri_obelezja.dijagrami
```

Opcija `--pdf` dodatno spaja slike u lokalni dokument `output/pdf/TPDS_KAT_CPO.pdf`. Za ponovni proračun proseka iz putanja dodaj `--obnovi` posle izvršavanja modula `tri_obelezja.izvoz`.

## Ponavljanje analize

Za ponovno treniranje potrebni su snimci iz [zajedničkog foldera](../README.md#podaci-i-obuka) za 16 osoba. Sledeće komande obnavljaju podatke, lične i zajednički model, kontrolne varijante sa 15 ulaza i proveru izbora ose.

```bash
python3 -m tri_obelezja.priprema
python3 -m tri_obelezja.eksperiment
python3 -m tri_obelezja.kontrola
python3 -m tri_obelezja.izvoz
python3 -m tri_obelezja.kalibracija
```

Za poređenje sa originalnim LocoD-om potrebne su i njegove sačuvane predikcije za AB15 do AB21. Ako su već dostupne, dovoljna je poslednja komanda. U novoj kopiji projekta prvo pokreni obuku i dva testa iz zajedničkog korena. Komanda `run` menja lokalne modele i rezultate originalnog projekta.

```bash
python3 project_locoD/loco.py run --holdout Ispitanici/Zavrsni_test
python3 project_locoD/loco.py holdout --roots Ispitanici/Dodatni --out tri_obelezja/Rezultati/ponovljeni_test
cp tri_obelezja/Rezultati/ponovljeni_test/detalji/predictions_history.parquet tri_obelezja/Rezultati/detalji/locod_AB18_AB21.parquet
python3 -m tri_obelezja.rezultati
```

## Kako radi proračun

- Filter od 15 Hz radi jednosmerno na 200 Hz. Posle proređivanja ostaje 100 Hz. Komplementarni filter koristi za butinu X i Y akcelerometra i Z žiroskopa, a za potkolenicu X i Z akcelerometra i −Y žiroskopa. Uzimamo da je ugaona brzina u radijanima po sekundi. Fiksne ose su aproksimacija montaže. Pri izboru dominantne ose Y za butinu koriste se X, Z i −Y. Ugao kolena je razlika procenjenih uglova, bez direktnog merenja ugla.
- Jednačine 4 i 5 koriste regresiju na prethodnih 40 i 20 uzoraka i koeficijent 0,9. Prethodni ciklus je aproksimiran poslednjih 120 uzoraka. Najmanji rasponi su 5°, 30°/s i 5°. Osnovno centriranje oduzima sredinu ekstrema. Kontrola ann_abs prati apsolutnu vrednost u jednačini 7 za obe komponente butine. Za koleno se u obe varijante koristi centriranje sa znakom.
- TPDS daje dve koordinate, KAT jednu, a CPO dva pomeraja. TPDS i KAT koriste 36 faznih intervala. Sa manje od 8 primera uključuju se susedni intervali, pa po potrebi cela klasa. Kovarijansi se na dijagonali dodaje 0,01. Gustine za TPDS i KAT sabiraju se kroz 50 uzoraka. Za CPO se koristi trenutna vrednost. Deljenje zbirom pet skorova daje 15 ulaza po jednačinama 12 do 17. To su relativne sličnosti, bez garancije kalibrisanih verovatnoća.
- Prošireni opis dodaje 35 statistika, 20 spektralnih amplituda, 30 proseka po segmentima, 10 korelacija i 15 opisa prvih razlika. Pet putanja pre ovih statistika ograničeno je na ±225. Učenje skalera i raspodela je odvojeno za svaku podelu. Za osnovnu mrežu korišćeno je 25 tanh neurona i 32 epohe. SVM koristi RBF jezgro i C = 15.
- Od 1,195 s posle početka probe odluke stižu na svakih 100 ms. Ocenjuju se trenuci kada je poslednji uzorak označen kao jedan od pet načina hoda. Raniji uzorci mogu obuhvatiti prelaz. Prag 0,5 za mrežu je posebna kontrola sa oznakom None. SVM nema uzdržavanje. Stajanje i prelazi nisu šesta i sedma klasa novog modela.
- Pri ponovnoj obuci raspodele se računaju iznova samo na odgovarajućim trening snimcima. Izvezene tabele ulaza služe za pregled test odluka. Ne treba ih nasumično deliti na trening i test jer različite podele koriste različite raspodele.

## Izvori

Liu i sar. (2023), [Machines 11, 235](https://doi.org/10.3390/machines11020235). Camargo i sar. (2021), [Journal of Biomechanics](https://doi.org/10.1016/j.jbiomech.2021.110320). Skup je dostupan preko [EPIC Lab](https://www.epic.gatech.edu/opensource-biomechanics-camargo-et-al/), [javnog Dropboxa](https://www.dropbox.com/sh/lhurwcy0znonh56/AAAPmVdrxh7M6FW-UYHyPHyza?dl=0) i repozitorijuma Mendeley Data ([prvi deo](https://doi.org/10.17632/fcgm3chfff.1), [drugi deo](https://doi.org/10.17632/k9kvm5tn3f.1)). Izvedeni podaci su filtrirani, normalizovani i grupisani po prozorima, uz [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Za zasebnu kopiju ponovo preuzetih proba AB18 do AB21 može se koristiti postojeći modul, a zatim priprema sa opcijom `--dodatni`.

```bash
python3 -m project_locoD.gait.download 'https://www.dropbox.com/sh/lhurwcy0znonh56/AAAPmVdrxh7M6FW-UYHyPHyza?dl=0' AB18 AB19 AB20 AB21 --output Ispitanici/Provera
python3 -m tri_obelezja.priprema --dodatni Ispitanici/Provera
```
