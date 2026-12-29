# bench

Compare libtorch (C) à NumPy et à la classe `Matrix` (Python pur, `matrix_py.py`).

```sh
python3 bench/compare.py                       # tous les cas
python3 bench/compare.py matmul --dtypes float64 --repeat 5 --out bench/resultats.md
```

Chaque dossier est un cas :

| Fichier | Rôle |
| --- | --- |
| `bench.c` | Programme C : `./bench n [f64]` affiche `ms=<temps> checksum=<contrôle>` |
| `case.py` | `NAME`, `SIZES` et `prepare(n, dtype)` : les opérations NumPy et Matrix |

Les trois versions utilisent les mêmes données (formule fixe) et la somme des
éléments du résultat sert de contrôle. Pour ajouter une fonction : créer un
dossier avec ces deux fichiers. `compare.py` le trouve seul.
