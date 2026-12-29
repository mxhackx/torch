# bench

Compare libtorch (C) à NumPy, à la classe `Matrix` (Python pur, `matrix_py.py`) et à
une version « Python optimisé » écrite pour l'occasion (listes natives, `b` transposée,
`sum(map(operator.mul, ...))`, `list(map(operator.add, ...))`).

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

- `matmul` : libtorch (`-O3 -flto`) est plus rapide que NumPy sans BLAS (de 1,1x à 1,5x),
  de 33 à 73 fois plus rapide que le Python optimisé, et de 76 à 160 fois plus
  rapide que la classe `Matrix`.
- Le Python optimisé est environ 2 à 2,5 fois plus rapide que `Matrix`, mais
  Python ne peut pas se rapprocher du C : la boucle interne reste dans
  l'interpréteur, et il n'y a pas de vectorisation.
- `add` et `dot` : libtorch est de 5 à 50 fois plus lent que NumPy, et seulement
  2 à 3 fois plus rapide que le Python optimisé (8 à 10 fois pour `Matrix`). Ces
  deux fonctions passent par le moteur générique élément par élément, non
  optimisé : c'est la prochaine marge de progrès.
