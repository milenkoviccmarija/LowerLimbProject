# Kako čitati rezultate LocoD

Istraživačko pitanje je koliko položaj senzora menja prepoznavanje hoda na
novom ispitaniku i koliko dobro sistem procenjuje i do tada neviđen nagib.
Svi ulazi potiču iz skupa [Camargo i saradnici](https://doi.org/10.1016/j.jbiomech.2021.110320).
Trening i test koriste isti laboratorijski protokol. Broj senzora i izbor
modela su deo istraživačkog poređenja.

## Obuhvat podataka

[Spisak ispitanika](../../Ispitanici/spisak.csv) obuhvata 2.172 para IMU signala i oznaka za hod po ravnom, rampe i stepenice. U obuci i prvobitnoj završnoj proveri korišćene su 1.624 probe. Dodatnih 548 proba za AB18 do AB21 uključeno je u [naknadno poređenje dva sistema](../../tri_obelezja/Rezultati/README.md).
U lokalnom skupu nedostaju AB23, AB24 i AB25 iz [drugog dela](https://doi.org/10.17632/k9kvm5tn3f.1) i AB27, AB28 i AB30 iz [trećeg dela](https://doi.org/10.17632/jj3r5f9pnf.1).

## Od signala do odluke

1. [gait/data.py](../gait/data.py) proverava tražene kanale, bar 240 uzoraka, konačne
   vrednosti, promenljivost svakog senzora i korak od 5 ms uz toleranciju 2%.
   Za ocenjivanje proverava i poklapanje vremena IMU i oznaka, izvorni snimak,
   zastavicu greške i `rampIncline`. Svaki izuzeti fajl i razlog ulaze u
   [quality.csv](LOSO/detalji/quality.csv). To su strukturne provere. Ne dokazuju ispravan položaj senzora.
2. Jednosmerni Butterworth filter drugog reda ima graničnu učestanost 15 Hz.
   Ulazne ose i norme ubrzanja i ugaone brzine daju statistike, korelacije,
   spektralne amplitude, promene, ugaoni pomeraj i obeležja orijentacije.
   Uzorci sa manjom rotacijom i normom ubrzanja bliskom jedinici dobijaju
   veću težinu pri proceni orijentacije. Prvi prozor je lokalna referenca.
   Ako je u njemu jak pokret, procena može biti lošija.
3. Odluka se donosi na svakih 20 uzoraka iz poslednjih 240. Prozor obuhvata
   najviše trenutni uzorak. Vreme početka rada je 1,195 s od prvog uzorka.
   Centrirana offline varijanta ocenjuje klasu 120 uzoraka ranije i koristi
   0,6 s budućeg signala. To je poređenje položaja prozora. Prozori na
   početku i kraju snimka nisu u potpuno istim vremenskim trenucima.
4. [gait/model.py](../gait/model.py) koristi odvojene modele. MLP sa slojevima 64 i 32
   bira između LW, RA, RD, SA i SD. Uči na referentnim trenucima ustaljenog
   hoda, a pri primeni radi na svim prozorima. Drugi MLP razlikuje aktivan
   hod, prelaz i ostale aktivnosti. Odluke se izglađuju jednosmerno.
   Stanje se resetuje pri svakoj novoj probi.
5. Za detektor `history` koriste se proseci i standardne devijacije poslednjih
   0,4 s, sada i 0,3 do 1,8 s ranije u koracima od 0,3 s. Nedostajući deo
   istorije na početku popunjava se prvim dostupnim prozorom. Detektor `full`
   koristi sva obeležja trenutnog prozora i prozora od pre 0,8 s. Oba koriste
   isti klasifikator načina hoda i isti regresor.
6. ExtraTrees regresor sa 60 stabala uči apsolutni nagib iz stvarnih rampi,
   bez broja rampe ili oznake kao ulaza. Za prihvaćene RA i RD odluke dodaje
   se predviđeni znak. Stepenice nemaju cilj u stepenima. Nulta vrednost za
   ravno je deo definicije. Ciljevi su nominalni nagibi postavke, a ne direktna
   merenja promene podloge tokom svakog koraka.

## Kontrola podele i nesigurnosti

- Profili `baseline`, `pair` i `offline` imaju istu [podelu snimaka](LOSO/detalji/splits_baseline.csv).
  Profili `full` i `history` dele [matricu za pet načina hoda](LOSO/detalji/confusion_full.csv).
  Rezultati za sedam stanja dostupni su odvojeno za [full](LOSO/detalji/states_full.csv)
  i [history](LOSO/detalji/states_history.csv). Ponovljena analiza pravi i lokalne kopije po profilu.
- [LOSO](LOSO/izvestaj.md) svaki put izdvaja jednog od devet
  ispitanika. Obeležja se standardizuju samo na treningu. Za profile `full`
  i `thigh` jedna od preostalih osoba služi za unutrašnju proveru temperature
  klasifikatora. Minimizuje se logaritamski gubitak na mreži 0,5–4,0 u
  koracima od 0,1. Model se potom ponovo obučava na svim trening osobama.
- Model za [završni test](Zavrsni_test/izvestaj.md) ponovo je
  obučen na AB06–AB14 sa medijanom temperatura. AB15–AB17 su izdvojeni
  posle izbora modela, pre pristupa njihovim rezultatima. Test ne poziva
  trening. Odbija preklapanje imena ispitanika ili identičnih IMU fajlova.
- Prag 0,75 primenjuje se na najveću verovatnoću klase tokom procenjenog
  aktivnog hoda. Ispod praga sledi UNKNOWN. Skor prelaza nije kalibrisan.
  Pouzdanost izbora načina hoda ne govori koliko je tačan nagib.
  [reliability.csv](LOSO/detalji/reliability.csv) poredi srednji skor i ostvarenu tačnost po intervalima.
- F1 za događaje koristi početke intervala TRANS sa tolerancijom ±0,5 s.
  Potvrda ulaska i izlaska zahteva tri uzastopne odluke. Svaki početak može
  biti uparen samo jednom, u vremenskom redosledu unutar iste probe.
  Kašnjenje je vreme potvrde umanjeno za početak na mreži od 100 ms.
  Vreme se ne pomera unazad. F1 po prozoru ocenjuje svaki trenutak zasebno.
- Proseci su po osobama. [pooled.csv](LOSO/detalji/pooled.csv) i matrice zabune daju drugi pogled,
  u kojem svaki prozor nosi istu težinu. Prozori se preklapaju, pa se
  intervali pouzdanosti računaju ponovnim izborom osoba, ne prozora.
  Modeli dele deo trening skupa. Intervali su opisni.

## Dodatni test nagiba

Za svaku od 54 kombinacije osobe i jednog od šest nagiba iz obuke se
izbacuje ta osoba i taj nagib kod svih ostalih osoba, u oba smera.
Kontrolni regresor ima 32 stabla i koristi najviše 8.000 trening prozora.
Rezultat na unutrašnjim nagibima govori o interpolaciji. Na najmanjem i
najvećem nagibu meri se ekstrapolacija. Stabla daju proseke poznatih
vrednosti i ne mogu preći njihov raspon. Poređenje sa medijanom meri
vrednost procene nagiba. Uticaj povratne veze iz regresije na izbor klase
nije testiran.

## Granice primene

Podaci su iz unapred snimljenih proba. Obrada odluka je kauzalna, dok se
kvalitet i format cele datoteke proveravaju pre obrade. Nisu mereni vreme
izvršavanja na uređaju, bezbednost kontrolera ili ponašanje korisnika
proteze. Sistem ne koristi referentne udare pete pri predikciji i ne tvrdi
da identifikuje biomehaničke faze koraka. Stajanje, neoznačeni intervali
idle i okretanje objedinjeni su u OTHER. Traka za trčanje je izostavljena
jer njena tabela uslova sadrži brzinu umesto uporedivih oznaka prelaza.
