# Wnioski

## Co działało?

### Etap wcześniejszy

| Model (start) | Augmentacja | top-1 | top-3 | top-5 | Czas |
|---|---|---|---|---|---|
| ResNet-18 (ImageNet) | nie | 60,6% | 81,9% | 88,6% | ok. 22 min |
| ResNet-18 (ImageNet) | tak | 72,8% | 90,1% | 94,4% | ok. 40 min |
| ResNet-50 (ImageNet) | nie | 72,0% | 89,2% | 93,5% | ok. 45 min |
| ResNet-50 (ImageNet) | tak | 78,8% | 94,5% | 96,8% | ok. 55 min |
| MobileNetV3 (ImageNet) | nie | 73,5% | 90,0% | 94,3% | ok. 21 min |
| MobileNetV3 (ImageNet) | tak | 78,4% | 93,8% | 96,4% | ok. 32 min |
| ResNet-50 (Oxford Pets) | nie | 71,3% | 89,2% | 93,4% | ok. 44 min |
| ResNet-50 (Food-101) | nie | 30,5% | 53,4% | 64,6% | ok. 66 min |

### Najlepsze val accuracy (wartości przybliżone, z wykresów)

| Model (start) | Bez augmentacji | Z augmentacją |
|---|---|---|
| ResNet-18 (ImageNet) | 62,7% | 72,8% |
| ResNet-50 (ImageNet) | 75,1% | 79,7% |
| MobileNetV3 (ImageNet) | 73,5% | 79,5% |
| ResNet-50 (Oxford Pets) | 74,8% | 78,3% |
| ResNet-50 (Food-101) | 35,3% | 54,4% |

### Augmentacja

Modele z wagami ImageNet, uczone z augmentacją od nowa, miały wyższe top-1: ResNet-18 o 12,2 pkt, ResNet-50 o 6,8 pkt, MobileNetV3 o 4,9 pkt. Przypuszczamy, że losowe kadrowanie, odbicia, obroty i zmiany kolorów utrudniały zapamiętywanie konkretnych zdjęć.

### MobileNetV3

Z augmentacją osiągnął prawie to samo top-1 co ResNet-50 (78,4% wobec 78,8%), w krótszym czasie i przy ok. 5 razy mniejszej liczbie parametrów. Tak mała różnica nie pozwala wskazać zwycięzcy.

### Punkt startowy

Bez augmentacji ResNet-50 z wag Pets (71,3%) był bliski ResNet-50 z ImageNet (72,0%). Start z Food-101 dał tylko 30,5%. Przyczyną może być odległa dziedzina, ale też sposób wytrenowania pobranych wag, którego nie zweryfikowałyśmy.

### Długość treningu

W ostatniej sesji z augmentacją ResNet-18, ResNet-50 i MobileNetV3 zyskały na walidacji tylko ok. 1 pkt, choć train loss dalej spadał. Train acc sięgał ok. 99%, a val acc nie przekroczył 80%.

## Ograniczenia

- Stanford Dogs pochodzi z ImageNet, co może zawyżać wyniki.
- Model zawsze wskazuje jedną ze 120 ras, także dla kundelka.
- Niektóre etapy różniły się liczbą epok, a niektóre próby były przerywane w trakcie z powodu ograniczeń sprzętowych.

## Co zrobiłybyśmy inaczej?

- Zapisywałybyśmy najlepsze wagi na dysk od razu po każdej poprawie, a nie dopiero na końcu sesji.
- Dodałybyśmy val loss.
- Przetestowałybyśmy modele na własnych zdjęciach.
- Można by dodać eksperymenty dla kilku seedów.

## Praktyczne zastosowanie

Aplikacja mobilna, która podpowiada rasę psa w ogłoszeniu, np. w ogłoszeniu schroniska. Osoba dodająca ogłoszenie robi zdjęcie, dostaje trzy propozycje i wybiera jedną z nich albo opcję „mieszaniec / nie wiem”.
MobileNetV3 z augmentacją wskazywał właściwą rasę na pierwszym miejscu w 78,4% przypadków, a w pierwszej trójce w 93,8%. Model sprawdza się więc lepiej jako podpowiedź niż jako automatyczna decyzja.
Taka aplikacja usprawniałaby dodawanie ogłoszeń, bardziej spójne nazwy ras i łatwiejsze wyszukiwanie psów o podobnym wyglądzie.