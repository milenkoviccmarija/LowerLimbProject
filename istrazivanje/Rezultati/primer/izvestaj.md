# Analiza snimka levelground_ccw_normal_01_01.mat

Identičan fajl nije pronađen u obuci. To samo po sebi ne potvrđuje da je osoba nova.

Profil `detaljno` koristi senzore na butini, potkolenici i stopalu. Proveren je signal na 200 Hz. Broj uzoraka je 4.152. Dobijeno je 196 odluka na svakih 0,1 s posle početnih 1,2 s.

![Vremenski prikaz](timeline.png)

## Potvrđeni počeci prelaza

9,295 s, 19,595 s

Vreme je izraženo u sekundama prema satu senzora. Trougao označava treću uzastopnu odluku za prelaz. Kratki intervali mogu ostati bez potvrde.

## Intervali

| Od (s) | Do (s) | Odluka | Medijana nagiba |
|---:|---:|---|---:|
| 1,195 | 9,095 | Ostalo | — |
| 9,095 | 10,295 | Prelaz | — |
| 10,295 | 11,495 | Ravno | 0,00° |
| 11,495 | 11,695 | Okret | — |
| 11,695 | 11,795 | Ravno | 0,00° |
| 11,795 | 11,995 | Okret | — |
| 11,995 | 12,095 | Ravno | 0,00° |
| 12,095 | 12,295 | Okret | — |
| 12,295 | 12,395 | Ravno | 0,00° |
| 12,395 | 15,395 | Okret | — |
| 15,395 | 16,795 | Ravno | 0,00° |
| 16,795 | 16,895 | Okret | — |
| 16,895 | 17,295 | Ravno | 0,00° |
| 17,295 | 17,395 | Okret | — |
| 17,395 | 18,095 | Ravno | 0,00° |
| 18,095 | 18,295 | Okret | — |
| 18,295 | 18,795 | Ravno | 0,00° |
| 18,795 | 18,895 | Prelaz | — |
| 18,895 | 19,095 | Ravno | 0,00° |
| 19,095 | 19,195 | Okret | — |
| 19,195 | 19,295 | Prelaz | — |
| 19,295 | 19,395 | Ostalo | — |
| 19,395 | 19,695 | Prelaz | — |
| 19,695 | 20,760 | Ostalo | — |

Nagib je pozitivan uz rampu, negativan niz rampu i po definiciji nula na ravnom. Za stepenice, ostale aktivnosti, prelaze i nesigurne odluke polje ostaje prazno. Sigurnost se odnosi na izbor između pet načina hoda, bez procene pouzdanosti detektora prelaza. Rezultat je namenjen istraživanju.

[Odluke](windows.csv) · [Intervali](intervals.csv) · [Prelazi](transitions.csv) · [Poreklo](run.json)

## Ciklusi leve i desne noge

[Kontakti pete i odizanja prstiju](dogadjaji.csv) · [Ciklusi](ciklusi.csv) · [Norme ugaonih brzina po fazi od 0 do 100%](faze.csv)

Oznake gcLeft i gcRight označavaju procenjenu stranu. Ciklus je dostupan tek posle sledećeg kontakta pete iste noge. Skorovi okreta i prelaza nisu kalibrisani.
