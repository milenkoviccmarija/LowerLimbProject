# LocoD · Analiza hoda

**[Pregledaj svih 388 proba završnog testa](Rezultati/Zavrsni_test/pregled.html)** · [Spisak ispitanika](../Ispitanici/spisak.csv) · [Metodologija](Rezultati/metodologija.md)

LocoD koristi senzore na butini, potkolenici i stopalu. Prepoznaje hod po ravnom, uspon i silazak na rampi i stepenicama. Na rampi procenjuje i nagib.

Za odvojenu procenu okreta, kontakata pete, odizanja prstiju i ciklusa obe noge koristi [profil detaljno](../istrazivanje/README.md#analiza-jednog-snimka). Dostupni su [primer na AB17](../istrazivanje/Rezultati/primer/izvestaj.md) i [poređenje detektora](../istrazivanje/Rezultati/izvestaj.md). Tabela ispod prikazuje prvobitni profil `history`.

## Rezultati

| Izveštaj | Ustaljeni hod | Sva stanja | Greška nagiba (MAE) | F1 početka prelaza |
|---|---:|---:|---:|---:|
| [Završni test na 3 nove osobe](Rezultati/Zavrsni_test/izvestaj.md) | 98,17% | 84,24% | 1,39° | 0,710 |
| [Poređenje senzora na 9 osoba (LOSO)](Rezultati/LOSO/izvestaj.md) | 96,22% | 81,36% | 1,26° | 0,664 |

Svaka osoba ima jednaku težinu. Tačnost za svih sedam stanja uključuje prelaze i ostale aktivnosti. Na završnom testu pada na 83,68% kada se i uzdržavanje od odluke računa kao greška.
Najveće ograničenje je 5,45 lažnih početaka prelaza u minutu. Istraživanje je sprovedeno u laboratoriji, bez validacije za upravljanje protezom.

## Ispitanici

| Grupa | Oznake | Uparene probe | Namena |
|---|---|---:|---|
| Obuka | AB06–AB14 | 1.236 | Izbor i obuka modela |
| Završni test | AB15–AB17 | 388 | Nezavisna provera |
| Dodatni | AB18–AB21 | 548 | Dodatni test u [poređenju dva sistema](../tri_obelezja/Rezultati/prosek.csv) |

Lokalno je dostupno 16 od 22 ispitanika iz studije. Originalni fajl `AB001.mat` je izdvojen u `Ispitanici/Ostalo` i ne ulazi u analizu.

## Pokretanje

Za pregled rezultata otvori `Rezultati/Zavrsni_test/pregled.html` u pregledaču. Za analizu iz [zajedničkog korena](../README.md) koristi Python 3.13 i [loco.py](loco.py). Na novom računaru prvo pokreni `python3 -m pip install -r requirements.txt`.

Primer predikcije zahteva lokalne modele i snimak AB17. Ako je repozitorijum tek preuzet, [pripremi snimke](../README.md#podaci-i-obuka) i pokreni `python3 project_locoD/loco.py run` za obuku.

```bash
python3 project_locoD/loco.py predict Ispitanici/Zavrsni_test/AB17/11_11_2018/ramp/imu/ramp_3_l_01_01.mat
```

Izveštaj za jedan snimak se čuva u `project_locoD/Rezultati/Analize`. Kod obrade je u [gait](gait), a obučeni modeli u lokalnom folderu `project_locoD/Modeli`.

| Komanda | Šta radi |
|---|---|
| `python3 project_locoD/loco.py holdout` | Ponavlja završni test sa sačuvanim modelima |
| `python3 project_locoD/loco.py report` | Obnavlja LOSO izveštaj iz sačuvanih predikcija |
| `python3 project_locoD/loco.py run --holdout Ispitanici/Zavrsni_test` | Ponovo obučava modele i zamenjuje modele i oba izveštaja |
| `python3 -m unittest discover -s tests` | Proverava kod |

Sirovi snimci, modeli i predikcije u formatu Parquet čuvaju se lokalno van Gita.

Podaci su izdvojeni iz skupa Camargo ([prvi deo](https://doi.org/10.17632/fcgm3chfff.1), [drugi deo](https://doi.org/10.17632/k9kvm5tn3f.1)) pod licencom [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
