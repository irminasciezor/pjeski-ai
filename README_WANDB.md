# Weights & Biases w projekcie pjeski-ai

## Gdzie działa W&B

Z W&B korzysta tylko `run.py`, czyli trening `resnet18`, `resnet50` i `mobilenet`.

## Ustawienia

Stałe na początku `run.py`:

| Stała | Domyślnie | Działanie |
|---|---|---|
| `WANDB_OFFLINE` | `True` | `True`: zapis tylko na dysk; `False`: wysyłanie na bieżąco |
| `WANDB_PROJECT` | `"pjeski-ai"` | nazwa projektu |
| `WANDB_WAGI` | `False` | `True`: dodatkowo zapisuje wagi jako artefakt |

## Przebiegi (runs)

Każdy model dostaje osobny przebieg o nazwie `<model>_z_aug_cont`, np. `resnet50_z_aug_cont`.

## Co jest logowane

### Konfiguracja (na starcie)

| Klucz | Znaczenie |
|---|---|
| `model` | nazwa modelu |
| `epochs_max` | limit epok |
| `lr` | początkowy learning rate |
| `scheduler` | `cosine_czas` |
| `early_stop_acc` | próg val accuracy kończący trening |
| `patience` | limit epok bez poprawy |
| `max_czas_sec` | limit czasu tej sesji |
| `czas_juz_sec` | czas z wcześniejszych sesji|
| `seed` | seed |
| `num_classes` | liczba ras |
| `augmentacja` | czy włączona augmentacja |
| `load_best` | czy włączone wczytywanie zapisanych wag |

### Po każdej pełnej epoce

`epoch`, `lr`, `train_loss`, `train_acc`, `val_acc`, `val_top3`, `val_macro_f1`

Pojedyncze batche nie są logowane. Epoka przerwana przez limit czasu nie trafia do W&B.

### Po treningu (summary)

| Klucz | Znaczenie |
|---|---|
| `best_epoch` | epoka z najlepszym val accuracy; `0` oznacza, że wag z dysku nie udało się poprawić |
| `best_val_acc` | najlepsze val accuracy |
| `test_acc`, `test_top3`, `test_macro_f1` | wyniki najlepszych wag na zbiorze testowym |

### Obrazy

| Klucz | Plik źródłowy w `wyniki/` |
|---|---|
| `krzywa` | `krzywa_<model>.png` |
| `cm_pelna` | `cm_<model>.png` |
| `cm_zblizenie` | `cm_zblizenie_<model>.png` |
| `przyklady_bledow` | `bledy_<model>.png` |

### Link do dashboard'u
https://forge.coreweave.com/wandb/pieski-ai/pjeski-ai?nw=nwuserdsw64165

### Co możemy tam znaleźć?

### Metryki treningu i walidacji

![Metryki treningu i walidacji](obrazki_readme/metryki_2026-12-3%20o%2020.27.11.png)

### Test, learning rate i epoki

![Test i learning rate i epoki](obrazki_readme/test_2026-12-3%20o%2020.27.29.png)

### System: karta graficzna | pamięć i procesor

![Karta graficzna](obrazki_readme/karta_2026-12-3%20o%2020.29.36.png)
![Pamiec i procesor](obrazki_readme/pamiec_2026-12-3%20o%2020.29.48.png)

### Najbardziej pewne błędy

![Pewne bledy](obrazki_readme/media_images_przyklady_bledow_12_6f45d0baf6656803fc3f.png)

### Najczęściej mylone rasy

![Mylone rasy](obrazki_readme/media_images_cm_zblizenie_12_714800add78ff313a524.png)

### Pełna macierz pomyłek

![Macierz pomylek](obrazki_readme/media_images_cm_pelna_12_dd78581837dfaafbb29a.png)