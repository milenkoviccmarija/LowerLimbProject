# Intelligent Prosthetic Knee

Dva istraživačka projekta koriste isti skup snimaka hoda [Camargo i sar.](https://doi.org/10.1016/j.jbiomech.2021.110320). Oba prepoznaju hod po ravnom, uspon i silazak na rampi i stepenicama. Rezultati opisuju laboratorijske snimke. Upravljanje protezom nije ispitano.

| Projekat | Ulazi | Tačnost na 7 novih osoba | Gde početi |
|---|---|---:|---|
| [LocoD](project_locoD/) | Butina, potkolenica i stopalo | 95,08% | [Metoda i rezultati](project_locoD/README.md) |
| [Tri obeležja](tri_obelezja/) | Butina i potkolenica, bez sile podloge | 81,45% | [Poređenje modela](tri_obelezja/Rezultati/README.md) |

Poređenje obuhvata istih 51.738 odluka na AB15 do AB21. Svaka osoba ima jednaku težinu. Za LocoD je dostupan i [prvobitni test na tri osobe](project_locoD/Rezultati/Zavrsni_test/izvestaj.md). Na novim snimcima poznatih osoba model sa tri grupe obeležja postiže 96,47%. [Tabela rezultata](tri_obelezja/Rezultati/prosek.csv) razdvaja ove provere.

## Dijagrami za pet načina hoda

[TPDS](tri_obelezja/Rezultati/dijagrami/TPDS.png) prikazuje faznu putanju butine, [KAT](tri_obelezja/Rezultati/dijagrami/KAT.png) promenu ugla kolena kroz korak, a [CPO](tri_obelezja/Rezultati/dijagrami/CPO.png) pomeraj centra putanje. [Slike sa objašnjenjima](tri_obelezja/Rezultati/README.md#dijagrami-obeležja) prikazuju podatke svih 16 ispitanika. Za [ponovno crtanje](tri_obelezja/README.md#crtanje-dijagrama) dovoljne su dve CSV tabele iz repozitorijuma.

## Pokretanje

Sve komande iz oba uputstva pokreću se iz ovog foldera. Potreban je Python 3.13. Testovi rade bez snimaka i obučenih modela.

```bash
python3 -m pip install -r requirements.txt
python3 -m unittest discover -s tests
python3 project_locoD/loco.py --help
python3 -m tri_obelezja.predikcija --help
```

## Podaci i obuka

Oba projekta dele [spisak ispitanika](Ispitanici/spisak.csv), [zavisnosti](requirements.txt) i [testove](tests/). Sirovi snimci, modeli, Parquet tabele, privatni dokumenti i arhive ostaju lokalno. Za pregled tabela i grafikona dovoljno je preuzeti repozitorijum.

Za treniranje su potrebni parovi datoteka iz direktorijuma `imu` i `conditions` za aktivnosti `levelground`, `ramp` i `stair`. U [javnom skupu EPIC Lab](https://www.epic.gatech.edu/opensource-biomechanics-camargo-et-al/) svaka osoba ima folder sa datumom merenja, tipom aktivnosti i podacima. Sledeće komande preuzimaju potrebne delove u zajednički direktorijum.

```bash
CAMARGO='https://www.dropbox.com/sh/lhurwcy0znonh56/AAAPmVdrxh7M6FW-UYHyPHyza?dl=0'
python3 -m project_locoD.gait.download "$CAMARGO" AB06 AB07 AB08 AB09 AB10 AB11 AB12 AB13 AB14 --output Ispitanici/Obuka
python3 -m project_locoD.gait.download "$CAMARGO" AB15 AB16 AB17 --output Ispitanici/Zavrsni_test
python3 -m project_locoD.gait.download "$CAMARGO" AB18 AB19 AB20 AB21 --output Ispitanici/Dodatni
```

Prvo se mogu obnoviti [LocoD i njegove predikcije](project_locoD/README.md#pokretanje), a zatim [modeli sa tri grupe obeležja i uporedne tabele](tri_obelezja/README.md#ponavljanje-analize). Naknadna provera usmerenja senzora izdvojena je u [posebnu tabelu](tri_obelezja/Rezultati/kalibracija.csv).

Podaci potiču iz [prvog](https://doi.org/10.17632/fcgm3chfff.1) i [drugog dela](https://doi.org/10.17632/k9kvm5tn3f.1) skupa Camargo pod licencom [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Za analizu su filtrirani, grupisani po vremenskim prozorima i pretvoreni u obeležja. Metoda sa dva senzora prilagođena je prema radu [Liu i sar. (2023)](https://doi.org/10.3390/machines11020235).
