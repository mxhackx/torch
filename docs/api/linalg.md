---
title: Algèbre linéaire avec libtorch : matrice identité et diagonale
description: Créer une matrice identité (carrée, rectangulaire ou en batch) et passer d'un vecteur à une matrice diagonale avec linalg_eye et linalg_diag, en C avec libtorch.
---
# Algèbre linéaire

Le module `linalg` rassemble les fonctions de calcul matriciel. Il contient pour
l'instant deux fonctions de construction. Chaque résultat est un **nouveau
tenseur contigu** à libérer avec `tensor_release`.

## Convention

Une matrice est formée par les **deux dernières dimensions** `(y, x)` : y lignes
et x colonnes. Les dimensions précédentes forment un **batch** de matrices.

| shape | Lecture |
| --- | --- |
| `{3, 3}` | une matrice 3 x 3 |
| `{2, 4}` | une matrice rectangulaire de 2 lignes et 4 colonnes |
| `{5, 3, 3}` | un batch de 5 matrices 3 x 3 |

## Exemple

```c
#include "main.h"

int main(void)
{
    const uint64_t shape[2] = {2, 3};
    const uint64_t vshape[1] = {3};
    const double values[3] = {1.0, 2.0, 3.0};
    tensor_t *eye = linalg_eye(2, shape, DT_FLOAT64);        /* 1 0 0 / 0 1 0 */
    tensor_t *v = tensor_from_data(values, sizeof(values), 1, vshape, 1,
        DT_FLOAT64);
    tensor_t *diag = linalg_diag(v, 0);                      /* diag(1, 2, 3) */
    tensor_t *back = linalg_diag(diag, 0);                   /* 1 2 3         */

    if (!eye)
        fprintf(stderr, "%s\n", last_error());
    /* ... lire avec tensor_get, puis libérer avec tensor_release ... */
    return 0;
}
```

## Les fonctions

| Fonction | Rôle |
| --- | --- |
| `linalg_eye(ndim, shape, dtype)` | Matrice identité : 1 sur la diagonale, 0 ailleurs |
| `linalg_diag(tensor, k)` | Vecteur vers matrice diagonale, ou matrice vers sa diagonale `k` |
| `linalg_diagonal(tensor, k)` | Diagonale `k` de chaque matrice d'un tenseur (batch) |

### linalg_eye

```c
tensor_t *linalg_eye(uint8_t ndim, const uint64_t *shape, dtype_t dtype);
```

- `ndim` vaut au moins 2. En dessous, la fonction échoue.
- La matrice peut être **rectangulaire** : la diagonale s'arrête à `min(y, x)`.
- Avec plus de 2 dimensions, **chaque matrice du batch** reçoit sa diagonale.
- Les 6 dtypes sont acceptés, et le 1 est écrit dans le bon type.

### linalg_diag

```c
tensor_t *linalg_diag(const tensor_t *tensor, int64_t k);
```

| Entrée | Résultat |
| --- | --- |
| vecteur de n éléments | matrice carrée de côté n + \|k\| avec le vecteur sur la diagonale `k` |
| matrice y x x | vecteur de sa diagonale `k` |

- Le dtype est conservé.
- Une entrée de 3 dimensions ou plus échoue (utilisez `linalg_diagonal`).
- `k` décale la diagonale : 0 pour la principale, positif au-dessus, négatif en
  dessous. Pour une matrice y x x, la diagonale a `min(y, x - k)` éléments si
  `k >= 0`, `min(y + k, x)` si `k < 0`, et **0 si `k` sort de la matrice**
  (vecteur vide, pas une erreur).

### linalg_diagonal

```c
tensor_t *linalg_diagonal(const tensor_t *tensor, int64_t k);
```

- `ndim` vaut au moins 2. Les deux dernières dimensions forment la matrice,
  les dimensions de tête sont conservées (batch).
- Le résultat a une dimension de moins : la dernière vaut la longueur de la
  diagonale `k`.
- Exemple, matrice 3x4 `0..11` : `k = 0` donne `[0, 5, 10]`, `k = 1` donne
  `[1, 6, 11]`, `k = -1` donne `[4, 9]`.

## Erreurs

| Message | Cause |
| --- | --- |
| `linalg_eye: ndim must be greater or equal to 2` | moins de 2 dimensions |
| `linalg_diag: invalid tensor` | tenseur `NULL` ou incohérent |
| `linalg_diag: ndim must be 1 or 2` | 3 dimensions ou plus |
| `linalg_diag: k is too large` | `n + \|k\|` dépasse la capacité d'un `uint64_t` |
| `linalg_diagonal: ndim must be greater or equal to 2` | moins de 2 dimensions |

Les échecs d'allocation viennent de `tensor_zeros` et gardent son message.

## À savoir

- Ces fonctions sont exportées par `libtorch.so`, mais `include/main.h` ne
  déclare pas encore le module `linalg` : incluez son `proto.h`
  (`api/src/linalg/include/proto.h`) après `main.h`.
- Les autres fonctions de `linalg` (produits, normes, inverse, décompositions)
  ne sont pas encore écrites.
