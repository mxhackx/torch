# Comparaison libtorch, NumPy et Matrix

Généré par `make bench-save` (voir [README](README.md)).

## Environnement

- Date : 2026-12-29
- Processeur : 11th Gen Intel(R) Core(TM) i7-1185G7 @ 3.00GHz (8 cœurs logiques, un seul utilisé)
- Compilateur : gcc (Ubuntu 13.3.0-6ubuntu2~24.04.2) 13.3.0, bibliothèque en `-O2` (Makefile de `api/`)
- Python 3.12.3, NumPy 1.26.4
- Mesures : médiane de 3 exécutions, chrono autour de l'opération seule

## Résultats

| fonction | dtype | n | Python Matrix (ms) | NumPy (ms) | libtorch C (ms) | NumPy ÷ C | Matrix ÷ C | contrôle |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| add | int32 | 100 | 1.02 | 0.00 | 0.10 | 0.02x | 9.77x | ok |
| add | int32 | 500 | 24.11 | 0.14 | 3.08 | 0.04x | 7.83x | ok |
| add | int32 | 1 000 | 87.13 | 0.84 | 10.38 | 0.08x | 8.39x | ok |
| add | int32 | 2 000 | - | 3.30 | 40.88 | 0.08x | - | ok |
| add | float64 | 100 | 1.03 | 0.01 | 0.15 | 0.08x | 6.82x | ok |
| add | float64 | 500 | 32.45 | 0.50 | 3.52 | 0.14x | 9.23x | ok |
| add | float64 | 1 000 | 133.93 | 1.63 | 13.23 | 0.12x | 10.12x | ok |
| add | float64 | 2 000 | - | 7.55 | 53.61 | 0.14x | - | ok |
| dot | int32 | 10 000 | 0.74 | 0.01 | 0.09 | 0.10x | 8.38x | ok |
| dot | int32 | 100 000 | 7.69 | 0.05 | 0.89 | 0.06x | 8.66x | ok |
| dot | int32 | 1 000 000 | 81.78 | 0.63 | 9.22 | 0.07x | 8.87x | ok |
| dot | int32 | 10 000 000 | - | 5.84 | 89.11 | 0.07x | - | ok |
| dot | float64 | 10 000 | 1.00 | 0.01 | 0.12 | 0.10x | 8.66x | ok |
| dot | float64 | 100 000 | 9.74 | 0.10 | 1.01 | 0.10x | 9.67x | ok |
| dot | float64 | 1 000 000 | 104.14 | 1.21 | 10.37 | 0.12x | 10.04x | ok |
| dot | float64 | 10 000 000 | - | 11.25 | 95.43 | 0.12x | - | ok |
| matmul | int32 | 100 | 51.86 | 0.54 | 0.66 | 0.81x | 78.22x | ok |
| matmul | int32 | 200 | 383.94 | 3.90 | 4.43 | 0.88x | 86.59x | ok |
| matmul | int32 | 500 | - | 75.27 | 69.56 | 1.08x | - | ok |
| matmul | int32 | 1 000 | - | 653.31 | 606.90 | 1.08x | - | ok |
| matmul | float64 | 100 | 54.68 | 0.51 | 0.76 | 0.68x | 72.33x | ok |
| matmul | float64 | 200 | 425.03 | 3.81 | 4.12 | 0.92x | 103.21x | ok |
| matmul | float64 | 500 | - | 54.89 | 60.76 | 0.90x | - | ok |
| matmul | float64 | 1 000 | - | 586.09 | 716.64 | 0.82x | - | ok |

Médiane de 3 mesures, un seul cœur. « NumPy ÷ C » et « Matrix ÷ C » > 1 : le C est plus rapide. « - » : trop lent pour être mesuré. NumPy 1.26.4.
