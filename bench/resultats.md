# Comparaison libfrost, NumPy et Matrix

Généré par `make bench-save` (voir [README](README.md)).

## Environnement

- Date : 2026-12-29
- Processeur : 11th Gen Intel(R) Core(TM) i7-1185G7 @ 3.00GHz (8 cœurs logiques, un seul utilisé)
- Compilateur : gcc (Ubuntu 13.3.0-6ubuntu2~24.04.2) 13.3.0, bibliothèque en `-O3` (Makefile de `api/`)
- Python 3.12.3, NumPy 1.26.4
- Mesures : médiane de 3 exécutions, chrono autour de l'opération seule

## Résultats

| fonction | dtype | n | Matrix (ms) | Python optimisé (ms) | NumPy (ms) | libfrost C (ms) | NumPy ÷ C | Python opt. ÷ C | Matrix ÷ C | contrôle |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| add | int32 | 100 | 2.75 | 0.73 | 0.01 | 0.34 | 0.02x | 2.11x | 7.99x | ok |
| add | int32 | 500 | 66.01 | 17.87 | 0.21 | 8.57 | 0.02x | 2.08x | 7.70x | ok |
| add | int32 | 1 000 | 259.98 | 76.98 | 1.15 | 32.36 | 0.04x | 2.38x | 8.03x | ok |
| add | int32 | 2 000 | - | 293.31 | 5.03 | 130.08 | 0.04x | 2.25x | - | ok |
| add | float64 | 100 | 3.55 | 0.85 | 0.02 | 0.42 | 0.06x | 2.04x | 8.48x | ok |
| add | float64 | 500 | 91.64 | 28.63 | 0.73 | 10.69 | 0.07x | 2.68x | 8.58x | ok |
| add | float64 | 1 000 | 359.81 | 118.55 | 3.97 | 39.62 | 0.10x | 2.99x | 9.08x | ok |
| add | float64 | 2 000 | - | 468.40 | 19.27 | 196.75 | 0.10x | 2.38x | - | ok |
| dot | int32 | 10 000 | 2.60 | 0.60 | 0.05 | 0.28 | 0.19x | 2.16x | 9.36x | ok |
| dot | int32 | 100 000 | 25.91 | 5.87 | 0.21 | 2.69 | 0.08x | 2.18x | 9.64x | ok |
| dot | int32 | 1 000 000 | 255.04 | 55.56 | 2.03 | 25.47 | 0.08x | 2.18x | 10.01x | ok |
| dot | int32 | 10 000 000 | - | 596.55 | 17.16 | 256.71 | 0.07x | 2.32x | - | ok |
| dot | float64 | 10 000 | 3.59 | 0.69 | 0.04 | 0.35 | 0.11x | 1.96x | 10.12x | ok |
| dot | float64 | 100 000 | 31.10 | 6.10 | 0.32 | 3.56 | 0.09x | 1.72x | 8.75x | ok |
| dot | float64 | 1 000 000 | 321.43 | 63.02 | 3.08 | 31.13 | 0.10x | 2.02x | 10.33x | ok |
| dot | float64 | 10 000 000 | - | 680.96 | 31.90 | 288.04 | 0.11x | 2.36x | - | ok |
| matmul | int32 | 100 | 141.49 | 61.66 | 2.04 | 1.86 | 1.09x | 33.08x | 75.91x | ok |
| matmul | int32 | 200 | 1 192.87 | 484.76 | 14.29 | 10.60 | 1.35x | 45.71x | 112.49x | ok |
| matmul | int32 | 500 | - | 7 457.20 | 218.61 | 159.29 | 1.37x | 46.82x | - | ok |
| matmul | int32 | 1 000 | - | - | 2 205.30 | 1 429.70 | 1.54x | - | - | ok |
| matmul | float64 | 100 | 134.89 | 55.11 | 1.39 | 1.19 | 1.17x | 46.47x | 113.73x | ok |
| matmul | float64 | 200 | 1 130.94 | 442.06 | 10.25 | 7.04 | 1.46x | 62.83x | 160.74x | ok |
| matmul | float64 | 500 | - | 7 799.48 | 160.31 | 106.14 | 1.51x | 73.48x | - | ok |
| matmul | float64 | 1 000 | - | - | 1 345.63 | 996.48 | 1.35x | - | - | ok |

Médiane de 3 mesures, un seul cœur. « NumPy ÷ C », « Python opt. ÷ C » et « Matrix ÷ C » > 1 : le C est plus rapide. « - » : trop lent pour être mesuré. NumPy 1.26.4.
