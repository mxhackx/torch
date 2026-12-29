# bench

Compare libtorch (C) à NumPy et à la classe `Matrix` (Python pur, `matrix_py.py`).

```sh
make bench                                     # tous les cas (à la racine)
make bench F=matmul                            # une seule fonction
make bench-save                                # écrit aussi bench/resultats.md
python3 bench/compare.py                       # équivalent à make bench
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

## Lecture des résultats

Les résultats complets sont dans [resultats.md](resultats.md), régénéré par
`make bench-save`. Les temps absolus changent d'une exécution à l'autre (fréquence
du processeur), mais les rapports restent stables.

- `matmul` : à partir de n=200, libtorch (`-O3`) est plus rapide que NumPy sans BLAS
  (de 1,1x à 1,5x), et de 90 à 170 fois plus rapide que la classe `Matrix`.
  À n=100, NumPy reste légèrement devant.
- `add` et `dot` : libtorch est de 7 à 50 fois plus lent que NumPy, mais environ
  8 à 10 fois plus rapide que `Matrix`. Ces deux fonctions passent par le moteur
  générique élément par élément, non optimisé.
