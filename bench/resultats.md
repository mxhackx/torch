# Comparaison libtorch, NumPy et Matrix

Généré par `make bench-save` (voir [README](README.md)).

## Environnement

- Date : 2026-12-29
- Processeur : 11th Gen Intel(R) Core(TM) i7-1185G7 @ 3.00GHz (8 cœurs logiques, un seul utilisé)
- Compilateur : gcc (Ubuntu 13.3.0-6ubuntu2~24.04.2) 13.3.0, bibliothèque en `-O3` (Makefile de `api/`)
- Python 3.12.3, NumPy 1.26.4
- Mesures : médiane de 3 exécutions, chrono autour de l'opération seule

## Résultats

| fonction | dtype | n | Python Matrix (ms) | NumPy (ms) | libtorch C (ms) | NumPy ÷ C | Matrix ÷ C | contrôle |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| add | int32 | 100 | 0.84 | 0.00 | 0.11 | 0.02x | 7.41x | ok |
| add | int32 | 500 | 26.61 | 0.12 | 2.81 | 0.04x | 9.48x | ok |
| add | int32 | 1 000 | 104.75 | 0.56 | 10.60 | 0.05x | 9.88x | ok |
| add | int32 | 2 000 | - | 3.41 | 44.99 | 0.08x | - | ok |
| add | float64 | 100 | 1.06 | 0.01 | 0.14 | 0.08x | 7.60x | ok |
| add | float64 | 500 | 37.20 | 0.49 | 3.39 | 0.14x | 10.99x | ok |
| add | float64 | 1 000 | 153.59 | 1.71 | 13.54 | 0.13x | 11.34x | ok |
| add | float64 | 2 000 | - | 7.59 | 57.00 | 0.13x | - | ok |
| dot | int32 | 10 000 | 0.80 | 0.01 | 0.09 | 0.09x | 8.69x | ok |
| dot | int32 | 100 000 | 9.66 | 0.06 | 0.97 | 0.07x | 10.00x | ok |
| dot | int32 | 1 000 000 | 93.02 | 0.69 | 8.84 | 0.08x | 10.53x | ok |
| dot | int32 | 10 000 000 | - | 6.01 | 94.14 | 0.06x | - | ok |
| dot | float64 | 10 000 | 0.97 | 0.01 | 0.11 | 0.12x | 8.51x | ok |
| dot | float64 | 100 000 | 11.34 | 0.10 | 1.02 | 0.10x | 11.12x | ok |
| dot | float64 | 1 000 000 | 125.55 | 1.24 | 10.61 | 0.12x | 11.83x | ok |
| dot | float64 | 10 000 000 | - | 11.47 | 105.19 | 0.11x | - | ok |
| matmul | int32 | 100 | 56.98 | 0.55 | 0.64 | 0.86x | 89.45x | ok |
| matmul | int32 | 200 | 447.94 | 4.43 | 4.01 | 1.10x | 111.65x | ok |
| matmul | int32 | 500 | - | 80.57 | 57.38 | 1.40x | - | ok |
| matmul | int32 | 1 000 | - | 670.18 | 548.27 | 1.22x | - | ok |
| matmul | float64 | 100 | 60.47 | 0.50 | 0.52 | 0.96x | 115.63x | ok |
| matmul | float64 | 200 | 494.73 | 4.05 | 2.90 | 1.40x | 170.65x | ok |
| matmul | float64 | 500 | - | 60.86 | 40.01 | 1.52x | - | ok |
| matmul | float64 | 1 000 | - | 566.93 | 375.29 | 1.51x | - | ok |

Médiane de 3 mesures, un seul cœur. « NumPy ÷ C » et « Matrix ÷ C » > 1 : le C est plus rapide. « - » : trop lent pour être mesuré. NumPy 1.26.4.
