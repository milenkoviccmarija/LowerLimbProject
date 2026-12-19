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

Izvor podataka je [Camargo i sar.](https://doi.org/10.1016/j.jbiomech.2021.110320). Izvedene tabele su filtrirane i obrađene u ovom projektu, uz [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Poređenje je sa [Liu i sar. (2023)](https://doi.org/10.3390/machines11020235).
