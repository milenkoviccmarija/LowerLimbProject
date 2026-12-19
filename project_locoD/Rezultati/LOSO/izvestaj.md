# Analiza hoda · Test na novom ispitaniku

Model ispravno bira jedan od pet načina hoda u **96,22%** slučajeva kada referentna oznaka potvrđuje ustaljeni hod. Na celoj vremenskoj liniji, uključujući prelaze i ostale aktivnosti, tačnost za sedam stanja iznosi **81,36%** pre uzdržavanja od odluke.

Analiza obuhvata AB06, AB07, AB08, AB09, AB10, AB11, AB12, AB13, AB14, 320 izvornih snimaka i 1.236 proba. Isključeno je 0 proba. Ukupno ima 191.109 odluka, od kojih 69.540 sa oznakom jednog od pet načina hoda.

U svakom krugu jedna osoba ostaje potpuno izvan obuke (LOSO). Proseci daju istu težinu svakom od 9 ispitanika. U matricama su sabrani svi test prozori. Jedan prozor traje 1,2 s, a nova odluka stiže svakih 100 ms. Za ocenu se koristi oznaka u trenutku odluke. Raniji deo prozora može obuhvatiti prelaz.

## Koliko senzora je potrebno

| Ulaz i model | Tačnost | Balansirana tačnost | Makro F1 |
|---|---:|---:|---:|
| Butina · osnovna statistika i ExtraTrees | 73,84% | 71,30% | 0,694 |
| Butina · MLP | 85,97% | 83,24% | 0,832 |
| Butina i potkolenica · MLP | 90,91% | 89,59% | 0,889 |
| Butina, potkolenica i stopalo · MLP | 96,22% | 96,38% | 0,963 |
| Tri senzora · MLP, centrirani prozor | 94,47% | 93,54% | 0,936 |

Poslednji red koristi 0,6 s budućeg signala. Ostali modeli koriste samo podatke dostupne do trenutka odluke. Goniometar, referentni ciklusi, naziv fajla, apsolutno vreme i oznake terena ne ulaze u model.

Tri senzora daju prosečno **10,25 procentnih poena** više od same butine (upareni 95% interval od 5,88 do 15,77 poena). Interval za tačnost sa tri senzora je 94,64% do 97,43%. Intervali su opisni, iz 5.000 bootstrap ponavljanja po osobama. Mali broj ispitanika ograničava zaključak.

![Tačnost i greške](modes.png)

LW označava ravno, RA i RD uspon i silazak na rampi, SA i SD uspon i silazak na stepenicama. U oba smera LW i RD zamenjeni su u 782 prozora, a RA i SA u 243.

## Rezultati na test grupama

| Test | Pet načina | Sedam stanja | F1 početka prelaza | MAE nagiba |
|---|---:|---:|---:|---:|
| AB06 | 96,94% | 74,25% | 0,591 | 1,21° |
| AB07 | 98,35% | 87,85% | 0,668 | 1,04° |
| AB08 | 95,85% | 84,23% | 0,641 | 1,41° |
| AB09 | 93,83% | 78,51% | 0,593 | 1,57° |
| AB10 | 97,91% | 83,75% | 0,743 | 1,50° |
| AB11 | 91,26% | 73,51% | 0,527 | 1,14° |
| AB12 | 96,76% | 83,31% | 0,778 | 1,11° |
| AB13 | 97,51% | 85,30% | 0,759 | 0,94° |
| AB14 | 97,52% | 81,52% | 0,676 | 1,44° |

## Nagib i granice procene

Za svih 36.819 prozora sa stvarnom oznakom rampe, greška veličine nagiba iznosi **1,26° MAE** i 1,63° RMSE. Stalna procena medijanom iz obuke daje 3,34° MAE. Kada se zahteva i predviđeni smer, sistem prijavljuje rampu na 80,77% stvarnih prozora rampe, sa greškom od 1,33° za te odluke. Za hod po ravnom izlaz je po definiciji 0°. Za stepenice nema procene nagiba.

### Nova osoba i nov nagib istovremeno

U dodatnom testu iz obuke su istovremeno izostavljeni jedna osoba i jedan nagib u oba smera. Prosek greške za unutrašnje nagibe je 1,09°. Na krajevima opsega raste na 3,84° za 5,2° i 6,67° za 18,0°. Stabla ne mogu pouzdano da procene vrednosti van raspona koji su videla. Ovaj eksperiment meri interpolaciju i ekstrapolaciju. Regresor ne menja izbor klase, pa ovi rezultati ne potvrđuju da regresija smanjuje zamene klasa.

[Svaka kombinacija osobe i izostavljenog nagiba](detalji/unseen_angles.csv)

## Prelazi i nesigurnost

TRANS obuhvata intervale promene označene u izvornom skupu. OTHER objedinjuje oznake idle, stajanje i okrete. Detekcija meri početak bilo kog takvog prelaza, nezavisno od smera. Početak se povezuje sa najviše jednom referentnom oznakom u opsegu ±0,5 s. Prelaz zatečen u prvom prozoru nema vidljiv početak.

Za vremensku liniju izabran je model sa istorijom kratkih prozora. U odnosu na osnovni detektor sa tri senzora F1 raste sa 0,621 na 0,664, a broj lažnih prijava sa 6,03 na 6,57 u minutu. Izbor je istraživački i oslanja se na ovo poređenje. U ovom poređenju svaka osoba jednom služi za testiranje.

Potvrda posle tri uzastopne odluke menja F1 sa 0,517 na **0,664** i broj lažnih prijava sa 20,33 na 6,57 u minutu. Medijana kašnjenja za sve uparene početke je 0,20 s. Broj uparenih početaka je 2.912 od 3.832. Ovaj pokazatelj ne uključuje vreme izvršavanja na uređaju.

Na pet ustaljenih klasa, uz prag 0,75, zadržano je 93,34% odluka sa tačnošću 98,32%. Na celoj liniji oznaka UNKNOWN se pojavljuje u 2,47% odluka. Ako se svaka takva odluka računa kao greška, tačnost je 80,21%. Sigurnost izbora klase ne meri pouzdanost detektora prelaza.

![Nagib i prelazi](terrain.png)

## Primer iz test skupa

Snimak `AB14/11_25_2018/ramp/ramp_3_l_01_01` nije učestvovao u obuci za prikazane odluke. Prva traka prikazuje oznake, a druga odluke. Trouglovi označavaju potvrđene početke prelaza.

![Primer](primer/timeline.png)

[Odluke](primer/windows.csv) · [Intervali](primer/intervals.csv) · [Prelazi](primer/transitions.csv)

## Ponovljivost i primena

Rezultati važe za snimljene laboratorijske uslove i raspored senzora iz skupa Camargo. Traka za trčanje nije uključena. Prozori se preklapaju. Ovo je istraživačka analiza bez validacije za upravljanje protezom ili kliničku upotrebu.

[Kvalitet podataka](detalji/quality.csv) · [Podela izvora](detalji/splits_full.csv) · [Sve metrike](detalji/by_fold.csv) · [Nagibi](detalji/by_slope.csv) · [Kalibracija](detalji/reliability.csv) · [Parametri](detalji/run.json)

Podaci su iz [Camargo i saradnici, Journal of Biomechanics, 2021](https://doi.org/10.1016/j.jbiomech.2021.110320), [Georgia Tech EPIC Lab](https://www.epic.gatech.edu/opensource-biomechanics-camargo-et-al/). Analiza koristi izdvojene IMU tabele i oznake iz [skupa Camargo](https://doi.org/10.17632/fcgm3chfff.1) pod licencom [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
