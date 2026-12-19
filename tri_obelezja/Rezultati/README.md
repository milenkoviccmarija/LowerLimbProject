# Rezultati sa tri grupe obeležja

[Pregled oba projekta](../../README.md) · [Uputstvo za skripte](../README.md) · [Primer 125 ulaza u CSV formatu](primer_125_AB17.csv)

| Provera | Tačnost |
|---|---:|
| Lični model, mreža sa 15 ulaza | 88,30% |
| Lični model, SVM sa 15 ulaza | 89,62% |
| Lični model, SVM sa 125 ulaza | 96,47% |
| Nove osobe, SVM sa 125 ulaza | 81,45% |
| Nove osobe, originalni LocoD | 95,08% |

Sve tri grupe TPDS, KAT i CPO računaju se iz signala butine i potkolenice, bez GRFPV. Kod ličnog modela ispitanik je poznat iz drugih snimaka. U poslednja dva reda svih sedam osoba ostaje izvan obuke.

- [Proseci](prosek.csv) i [rezultati po osobi](ispitanici.csv)
- [Zamene suprotnih smerova u poređenju sa radom](smerovi.csv) i [greške po nagibu](rampe.csv)
- [Naknadni eksperiment sa kalibracijom](kalibracija.csv)
- [Primer putanja](primer/ramp_3_l_01_01/putanje.csv), [odluke](primer/ramp_3_l_01_01/odluke.csv) i [matrice zabune](detalji/)
- [Izvorni snimci po test delovima](podele.csv) i [provere ulaznih fajlova](provere.csv)

## Dijagrami obeležja

Slike prikazuju pet načina hoda kod 16 osoba, od AB06 do AB21. Najpre računamo prosek za svaku osobu, zatim svim osobama dajemo jednaku težinu. Svaki način hoda ima svoju boju i simbol na sva tri dijagrama.

### TPDS · Fazna putanja butine

Svaka kriva povezuje 36 parova normalizovanog ugla i ugaone brzine butine. Krive za hod po ravnom i oba uspona delimično se preklapaju. Na malim grafikonima vidi se koliko se putanja razlikuje od osobe do osobe.

![TPDS za pet načina hoda sa prikazom putanja po ispitaniku](dijagrami/TPDS.png)

### KAT · Ugao kolena kroz fazu koraka

U osenčenom intervalu faze od 30° do 40° prosečan normalizovani ugao kolena pri usponu uz rampu iznosi 73,4, a pri silasku niz rampu −7,6. Stepeni na vodoravnoj osi označavaju fazu izračunatu iz kretanja butine.

![KAT sa istaknutim faznim intervalom od 30 do 40 stepeni](dijagrami/KAT.png)

### CPO · Pomeraj centra fazne putanje

Pri silasku niz stepenice srednji pomeraj po osi ugaone brzine iznosi +2,0 °/s. Za preostala četiri načina hoda proseci su između −42,2 i −27,8 °/s. Elipse opisuju rasipanje proseka među osobama. Svaka obuhvata središnjih 50% prilagođene dvodimenzionalne Gausove raspodele.

![CPO sa prosečnim pomerajima po ispitaniku i načinu hoda](dijagrami/CPO.png)

Za slike smo koristili 1.212.617 uzoraka na 100 Hz sa poznatom oznakom hoda, počevši od 120. uzorka svake probe. Tabele [faza](dijagrami/faze.csv) i [centara](dijagrami/centri.csv) sadrže proseke po osobi i broj uzoraka `n`. Slike služe za opis celog skupa. Model zasebno uči raspodele iz trening snimaka, a tačnost se računa iz odluka na 10 Hz.

Izvor podataka je [Camargo i sar.](https://doi.org/10.1016/j.jbiomech.2021.110320). Izvedene tabele su filtrirane i obrađene u ovom projektu, uz [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Poređenje je sa [Liu i sar. (2023)](https://doi.org/10.3390/machines11020235).
