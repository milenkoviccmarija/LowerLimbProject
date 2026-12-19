# Završna provera na novim osobama

[Pregled svih snimaka](pregled.html)

Model je obučen na AB06, AB07, AB08, AB09, AB10, AB11, AB12, AB13, AB14. Izbor senzora, detektora, temperature i praga 0,75 završen je pre ocenjivanja na AB15, AB16, AB17. Proverene su oznake ispitanika i kontrolne sume IMU fajlova. Model nije dodatno prilagođavan.

Test obuhvata 388 proba. Broj odluka je 57.084. Isključeno je 0 proba. Svaka osoba ima istu težinu u proseku.

| Ispitanik | Pet načina | Makro F1 | Sedam stanja | MAE nagiba | F1 početka prelaza |
|---|---:|---:|---:|---:|---:|
| AB15 | 96,77% | 0,971 | 83,62% | 1,47° | 0,732 |
| AB16 | 98,31% | 0,987 | 81,09% | 1,39° | 0,660 |
| AB17 | 99,43% | 0,995 | 88,00% | 1,31° | 0,739 |
| Prosek | 98,17% | 0,984 | 84,24% | 1,39° | 0,710 |

Tačnost za pet načina hoda ocenjena je u trenucima sa ustaljenom referentnom klasom. Sedam stanja uključuje i prelaze i grupu ostalih aktivnosti. Kada se i uzdržavanje računa kao greška, tačnost svih odluka je 83,68%. Uz prag sigurnosti, klasifikator pet načina zadržava 96,80% odluka sa tačnošću 99,29%.

Na svim referentnim rampama MAE za veličinu nagiba je 1,39°. Sistem prijavljuje rampu na 88,81% tih prozora, sa MAE uključujući smer od 1,37°. Detektor prijavljuje 5,45 lažnih početaka prelaza u minutu pri toleranciji od ±0,5 s. Rezultati su ograničeni na isti laboratorijski protokol.

## Primer · AB17/11_11_2018/ramp/ramp_3_l_01_01

![Realan test detekcije](primer/timeline.png)

[Odluke](primer/windows.csv) · [Intervali](primer/intervals.csv) · [Prelazi](primer/transitions.csv) · [Metrike](detalji/by_subject.csv) · [Kvalitet](detalji/quality.csv) · [Modeli](detalji/run.json)
