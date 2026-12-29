# Comparaison libtorch, NumPy et Matrix

| fonction | dtype | n | Python Matrix (ms) | NumPy (ms) | libtorch C (ms) | NumPy ÷ C | Matrix ÷ C | contrôle |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| add | int32 | 100 | 3.54 | 0.01 | 0.39 | 0.02x | 9.16x | ok |
| add | int32 | 500 | 73.16 | 0.27 | 12.67 | 0.02x | 5.77x | ok |
| add | int32 | 1 000 | 314.67 | 1.05 | 38.84 | 0.03x | 8.10x | ok |
| add | int32 | 2 000 | - | 5.98 | 154.06 | 0.04x | - | ok |
| add | float64 | 100 | 3.79 | 0.02 | 0.49 | 0.05x | 7.79x | ok |
| add | float64 | 500 | 99.53 | 0.57 | 11.63 | 0.05x | 8.56x | ok |
| add | float64 | 1 000 | 378.81 | 2.83 | 46.23 | 0.06x | 8.19x | ok |
| add | float64 | 2 000 | - | 13.51 | 167.15 | 0.08x | - | ok |
| dot | int32 | 10 000 | 2.88 | 0.03 | 0.30 | 0.08x | 9.64x | ok |
| dot | int32 | 100 000 | 25.21 | 0.26 | 2.75 | 0.09x | 9.17x | ok |
| dot | int32 | 1 000 000 | 226.18 | 1.95 | 26.54 | 0.07x | 8.52x | ok |
| dot | int32 | 10 000 000 | - | 17.01 | 248.17 | 0.07x | - | ok |
| dot | float64 | 10 000 | 3.14 | 0.04 | 0.30 | 0.12x | 10.38x | ok |
| dot | float64 | 100 000 | 30.36 | 0.33 | 3.15 | 0.11x | 9.63x | ok |
| dot | float64 | 1 000 000 | 288.56 | 3.18 | 30.71 | 0.10x | 9.40x | ok |
| dot | float64 | 10 000 000 | - | 31.33 | 293.66 | 0.11x | - | ok |
| matmul | int32 | 100 | 153.13 | 1.97 | 2.08 | 0.95x | 73.72x | ok |
| matmul | int32 | 200 | 1 179.62 | 12.96 | 14.27 | 0.91x | 82.65x | ok |
| matmul | int32 | 500 | - | 217.43 | 190.70 | 1.14x | - | ok |
| matmul | int32 | 1 000 | - | 2 521.43 | 1 604.39 | 1.57x | - | ok |
| matmul | float64 | 100 | 151.55 | 1.57 | 2.21 | 0.71x | 68.61x | ok |
| matmul | float64 | 200 | 1 207.10 | 10.83 | 12.43 | 0.87x | 97.15x | ok |
| matmul | float64 | 500 | - | 159.28 | 175.81 | 0.91x | - | ok |
| matmul | float64 | 1 000 | - | 1 380.99 | 1 451.46 | 0.95x | - | ok |

Médiane de 3 mesures, un seul cœur. « NumPy ÷ C » et « Matrix ÷ C » > 1 : le C est plus rapide. « - » : trop lent pour être mesuré. NumPy 1.26.4.
