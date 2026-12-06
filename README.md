# pjeski-ai: klasyfikacja ras psów (Stanford Dogs)

Projekt klasyfikuje 120 ras psów na zdjęciach ze zbioru [Stanford Dogs](http://vision.stanford.edu/aditya86/ImageNetDogs/). Porównuje:

- **ResNet-18**, **ResNet-50** i **MobileNetV3-Large** z wagami startowymi z ImageNet,
- **ResNet-50** douczany z wag modelu dla **Oxford-IIIT Pets** (37 klas),
- **ResNet-50** douczany z wag modelu dla **Food-101** (101 klas).

## Struktura projektu

```text
.
├── data/
│   └── Images/                     # zbiór Stanford Dogs, jeden folder na rasę
│       ├── n02085620-Chihuahua/
│       │   └── *.jpg
│       └── ...
│
├── przygotowanie_danych.py         # Dataset, podział 80/10/10, augmentacja, DataLoadery
├── models.py                       # budowa ResNet-18, ResNet-50, MobileNetV3
├── run.py                          # trening 3 modeli, test, analiza błędów, W&B
├── douczanie_pets.py               # ResNet-50: Oxford Pets -> rasy psów
├── douczanie_jedzenie.py           # ResNet-50: Food-101 -> rasy psów
├── ewaluacja.py                    # porównanie wszystkich zapisanych modeli na teście
├── analiza_bledow.py               # macierze pomyłek, najsłabsze rasy, przykłady błędów
├── metryki.py                      # accuracy, top-3, macro-F1
├── scheduler.py                    # cosine LR (po epokach lub po czasie)
├── gpu_utils.py                    # przygotowanie GPU, wyłączenie cuDNN
├── io_utils.py                     # zapis wykresów i wag z ponawianiem prób
├── logowanie.py                    # logi na konsolę i do plików
│
├── EDA.ipynb                       # eksploracja zbioru
├── POC_przygotowanie_danych.ipynb  # PoC: dane dla 10 ras
├── przygotowanie_danych.ipynb      # kopia powyższego, używana przez POC_model
├── POC_model.ipynb                 # PoC: ResNet-18 na 10 rasach
├── demo.ipynb                      # predykcje z zapisanych modeli
│
├── wagi/                           # (generowany) wagi modeli i mapa klas
├── wyniki/                         # (generowany) metryki, historie, wykresy
├── logi/                           # (generowany) logi tekstowe
├── plots/                          # (generowany) wykresy z notebooków
└── wandb/                          # (generowany) przebiegi W&B w trybie offline
```

## Foldery

### `data/`

Dane wejściowe, które trzeba pobrać samodzielnie. Po rozpakowaniu archiwum ze zdjęciami foldery ras powinny znaleźć się w `data/Images/`.

### `wagi/`

| Plik | Tworzy go | Zawartość |
|---|---|---|
| `resnet18.pt`, `resnet50.pt`, `mobilenet.pt` | `run.py` | najlepsze wagi (wg val accuracy) |
| `id_to_class.json` | `run.py` | mapowanie numer klasy -> nazwa folderu rasy |
| `oxford_pets_resnet50.pth` | `douczanie_pets.py` | pobrane wagi startowe (Oxford Pets) |
| `douczanie_pets_dogs.pt` | `douczanie_pets.py` | model po douczeniu na psach |
| `jedzenie_food101_resnet50.pth` | `douczanie_jedzenie.py` | pobrane wagi startowe (Food-101) |
| `douczanie_jedzenie_dogs.pt` | `douczanie_jedzenie.py` | model po douczeniu na psach |

### `wyniki/`

`<model>` to `resnet18`, `resnet50` lub `mobilenet`.

| Plik | Tworzy go | Zawartość |
|---|---|---|
| `historia_<model>.csv`, `krzywa_<model>.png` | `run.py` | przebieg treningu |
| `cm_<model>.csv`, `cm_<model>.png` | `run.py` | pełna macierz pomyłek |
| `cm_zblizenie_<model>.png` | `run.py` | 10 najczęściej mylonych ras |
| `pomylki_<model>.csv` | `run.py` | do 30 najczęstszych par pomyłek |
| `bledy_<model>.png` | `run.py` | do 12 błędów o największej pewności modelu |
| `historia_douczanie_pets.csv`, `krzywa_douczanie_pets.png` | `douczanie_pets.py` | przebieg douczania |
| `historia_douczanie_jedzenie.csv`, `krzywa_douczanie_jedzenie.png` | `douczanie_jedzenie.py` | przebieg douczania |
| `test_acc.csv` | `ewaluacja.py` | test accuracy, top-3 i macro-F1 wszystkich modeli |

Lista najsłabszych ras trafia do logu danego modelu w `logi/`.

### `logi/`

Pliki `<nazwa>_<RRRRMMDD_GGMMSS>.log`: `run_sesja`, po jednym na model, `douczanie_pets`, `douczanie_jedzenie` i `ewaluacja_test`.

### `plots/`

`rozklad_klas.png`, `wymiary_obrazow.png`, `przyklady.png` (z `EDA.ipynb`) oraz `batch_przyklady.png` (z notebooków przygotowania danych).

## Instalacja

```bash
python -m venv .venv
source .venv/bin/activate
pip install torch torchvision numpy matplotlib pillow scikit-learn wandb jupyter
```

Przy pierwszym użyciu modeli potrzebny jest internet (pobranie wag ImageNet i wag startowych do douczania).

## Uruchomienie

```bash
jupyter notebook EDA.ipynb       # 1. (opcjonalnie) przegląd danych
python przygotowanie_danych.py   # 2. szybki test wczytywania danych
python run.py                    # 3. trening ResNet-18, ResNet-50, MobileNetV3
python douczanie_pets.py         # 4. douczanie z Oxford Pets
python douczanie_jedzenie.py     # 5. douczanie z Food-101
python ewaluacja.py              # 6. porównanie modeli na zbiorze testowym
jupyter notebook demo.ipynb      # 7. predykcje na przykładowych zdjęciach
```

`demo.ipynb` wymaga wcześniejszego uruchomienia `run.py`. Model do demo wybiera się zmienną `MODEL_NAME` (domyślnie `resnet50`).

## Dane

| | |
|---|---|
| Liczba ras | 120 |
| Liczba zdjęć | 20 580 |
| Zdjęć na rasę | 148-252 |
| Podział train / val / test | 80 / 10 / 10 (16 464 / 2 058 / 2 058), stratyfikowany |
| Seed | 2718 |

- **Trening:** `RandomResizedCrop(224)`, normalizacja ImageNet.
- **Walidacja i test:** `Resize(256)`, `CenterCrop(224)`, normalizacja ImageNet.

## Konfiguracja treningu

| Parametr | Wartość |
|---|---|
| Optymalizator | Adam |
| Funkcja straty | cross-entropy |
| Learning rate | `1e-4`, cosine annealing po czasie |
| Batch size | 32 |
| Limit czasu | 2 h na model (w `run.py` pomniejszone o `CZAS_JUZ_SEC`) |
| Wybór wag | najlepsze val accuracy |

## Proof of concept

Notebooki `POC_*` to wczesna wersja pipeline'u na 10 losowo wybranych rasach (1779 zdjęć, podział 1423 / 178 / 178): ResNet-18, 5 epok, `lr=0.001`, bez augmentacji. `POC_model.ipynb` wczytuje dane przez `%run przygotowanie_danych.ipynb`.
