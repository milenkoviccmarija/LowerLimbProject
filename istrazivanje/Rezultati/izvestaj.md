# Analiza hoda kod novih ispitanika

Tačnost sa senzorom na butini iznosi **85,97%**, a **96,22%** sa tri IMU senzora. Isti test obuhvata 69.540 odluka o ustaljenom hodu iz 1.236 proba. U svakom krugu jedna od devet osoba AB06–AB14 ostaje van obuke. Svaka osoba ima jednaku težinu u proseku. Izvorni snimci potiču iz skupa Camargo.

![Senzori i razlike po osobama](poredjenje.png)

## 1. Položaj senzora

| Ulaz ili model | Tačnost | Balansirana tačnost | Makro F1 |
|---|---:|---:|---:|
| Butina | 85,97% | 83,24% | 0,832 |
| Potkolenica | 85,78% | 82,88% | 0,825 |
| Butina i potkolenica | 90,91% | 89,59% | 0,889 |
| Butina, potkolenica i stopalo | 96,22% | 96,38% | 0,963 |
| Butina, potkolenica i platforma sile | 91,69% | 90,82% | 0,897 |

Isti MLP koristi poslednjih 1,2 s signala. Nova odluka stiže na svakih 100 ms. Platforma je laboratorijsko poređenje. Njen doprinos može zavisiti od rasporeda ploča i pokrivenosti podloge.

[Rezultati po osobi](senzori_osobe.csv) · [Matrice zabune](senzori_matrice.csv) · [Poreklo proba](poreklo.csv)

## 2. Doprinos grupa obeležja

Za svaku kombinaciju koristimo istu malu neuronsku mrežu i iste trening prozore. Svaka grupa daje po pet skorova. Poređenje meri doprinos grupa skorova. Faza za KAT takođe potiče od butine.

| Ulaz ili model | Tačnost | Balansirana tačnost | Makro F1 |
|---|---:|---:|---:|
| TPDS | 50,41% | 52,06% | 0,482 |
| KAT | 67,54% | 67,33% | 0,648 |
| CPO | 41,56% | 47,78% | 0,413 |
| TPDS + KAT | 72,41% | 72,24% | 0,701 |
| TPDS + CPO | 57,70% | 60,71% | 0,570 |
| KAT + CPO | 70,34% | 71,23% | 0,686 |
| TPDS + KAT + CPO | 73,35% | 73,19% | 0,714 |

### Klasifikatori sa istih 15 ulaza

| Ulaz ili model | Tačnost | Balansirana tačnost | Makro F1 |
|---|---:|---:|---:|
| MLP | 73,35% | 73,19% | 0,714 |
| SVM | 72,88% | 72,83% | 0,715 |
| ExtraTrees | 72,16% | 72,46% | 0,700 |
| XGBoost | 73,11% | 73,27% | 0,713 |

Prošireni SVM sa 110 dodatnih opisa putanja postiže **84,91%** (makro F1 0,839). To je zasebna provera sa 125 ulaza.

[Rezultati po osobi](obelezja_osobe.csv) · [Matrice zabune](obelezja_matrice.csv)

## 3. Da li procena nagiba menja odluku?

| Ulaz ili model | Tačnost | Balansirana tačnost | Makro F1 |
|---|---:|---:|---:|
| A · Butina i konstantna nula | 86,62% | 84,51% | 0,841 |
| B · Butina i procenjena veličina nagiba | 87,13% | 85,31% | 0,848 |

Prosečna razlika B − A iznosi **0,51 procentnih poena**. Rezultat raste kod 4 od 9 osoba. Opisni 95% interval dobijen ponovnim izborom osoba iznosi od -0,94 do 2,10 poena. Interval obuhvata nulu, pa podaci ne potvrđuju dosledno poboljšanje.

| Zamene u oba smera, svi prozori | A | B |
|---|---:|---:|
| Ravno i silazak niz rampu | 2.946 | 2.985 |
| Uspon uz rampu i uz stepenice | 1.449 | 1.301 |

Nulta kolona drži ulaznu dimenziju i početne težine jednakim. Zbog nje se A razlikuje od osnovnog modela butine. Svaki regresor izostavlja i spoljnu test osobu i osobu kojoj daje obeležje za obuku klasifikatora.

[Podele regresora](nagib_podele.csv) · [Rezultati po osobi](nagib_osobe.csv) · [Matrice](nagib_matrice.csv)

## 4. Okreti i prelazi

Polazni detektor svrstava okrete u OTHER. Novi detektor izdvaja TURN kao osmo stanje. F1 početka prelaza meri potvrdu u opsegu ±0,5 s. Kašnjenje se računa samo za uparene početke.

| Provera | Detektor | F1 prelaza | Lažni počeci/min | F1 okreta |
|---|---|---:|---:|---:|
| AB06–AB14 · LOSO | polazni | 0,664 | 6,57 | — |
| AB06–AB14 · LOSO | TURN | 0,672 | 6,47 | 0,691 |
| AB15–AB17 · provera | polazni | 0,710 | 5,45 | — |
| AB15–AB17 · provera | TURN | 0,696 | 4,87 | 0,635 |

AB15–AB17 su ranije korišćeni za proveru LocoD-a. Ovo je naknadno poređenje bez prilagođavanja na tim osobama. Razlika TURN u odnosu na polazni detektor iznosi -0,58 lažnih prijava u minutu i -0,015 za F1 početka prelaza. Polazni detektor ostaje podrazumevan.

### Tačnost osam stanja u okolini prelaza

Proseci potpunih intervala oko referentnog događaja, uz jednaku težinu svakog intervala. Jedan prozor može pripadati okolini više događaja.

| Provera | Trajanje | Pre početka | Od početka | Posle kraja |
|---|---:|---:|---:|---:|
| AB06–AB14 · LOSO | 0,5 s | 78,93% | 74,09% | 78,31% |
| AB06–AB14 · LOSO | 1,0 s | 78,03% | 76,39% | 84,27% |
| AB15–AB17 · provera | 0,5 s | 81,48% | 73,46% | 77,95% |
| AB15–AB17 · provera | 1,0 s | 81,95% | 75,91% | 84,60% |

AB06–AB14 · LOSO · [Kašnjenja po tipu](prelazi_tip.csv) · [Lažne prijave po aktivnosti](lazni.csv) · [Okolina po tipu](okolina_tip.csv) · [Matrica](stanja.csv) · [Po osobi](prelazi_osobe.csv)

AB15–AB17 · provera · [Kašnjenja po tipu](zavrsni/prelazi_tip.csv) · [Lažne prijave po aktivnosti](zavrsni/lazni.csv) · [Okolina po tipu](zavrsni/okolina_tip.csv) · [Matrica](zavrsni/stanja.csv) · [Po osobi](zavrsni/prelazi_osobe.csv)

## 5. Kontakt pete, odizanje prstiju i ciklusi

Detektori su izdvojili **25.788 završenih ciklusa** sa jednim odizanjem prstiju između kontakata iste pete. Događaji se uparuju jedan prema jedan uz toleranciju ±150 ms. Greška vremena se odnosi na uparene događaje.

| Noga | Događaj | Upareno / referentno | F1 | MAE vremena |
|---|---|---:|---:|---:|
| Leva | Kontakt pete | 13.982 / 15.083 | 0,902 | 39,5 ms |
| Leva | Odizanje prstiju | 13.407 / 14.777 | 0,891 | 30,5 ms |
| Desna | Kontakt pete | 14.151 / 14.712 | 0,939 | 22,9 ms |
| Desna | Odizanje prstiju | 13.849 / 14.511 | 0,931 | 21,2 ms |

![Normalizovane putanje](ciklusi.png)

Oba panela prikazuju iste IMU kanale, poravnate prema kontaktima različitih nogu. Prvo računamo prosek ciklusa svake osobe. Zatim svakoj osobi dajemo jednaku težinu. Ciklus se normalizuje tek kada je završen.

[Događaji po osobi](dogadjaji_osobe.csv) · [Primeri ciklusa](primer_ciklusa.csv) · [Faze](faze.csv)

Rezultati opisuju laboratorijske snimke i ne potvrđuju bezbednost upravljanja protezom.

[Primer analize snimka AB17](primer/izvestaj.md)
