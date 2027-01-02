---
title: Algèbre linéaire avec libfrost : identité, diagonale et triangulaires
description: Créer une matrice identité (carrée, rectangulaire ou en batch) et passer d'un vecteur à une matrice diagonale avec linalg_eye et linalg_diag, en C avec libfrost.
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
    tensor_t *v = tensor_from_data(values, sizeof(values), 1, vshape,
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
| `linalg_tril(tensor, k)` | Partie triangulaire inférieure : garde la diagonale `k` et en dessous |
| `linalg_triu(tensor, k)` | Partie triangulaire supérieure : garde la diagonale `k` et au-dessus |
| `linalg_vander(v, n_cols, increasing)` | Matrice de Vandermonde : les puissances de chaque valeur de `v` |
| `linalg_outer(a, b)` | Produit extérieur : `resultat[i][j] = a[i] * b[j]`, par lot |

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

### linalg_tril et linalg_triu

```c
tensor_t *linalg_tril(const tensor_t *tensor, int64_t k);
tensor_t *linalg_triu(const tensor_t *tensor, int64_t k);
```

- `tril` garde les éléments (i, j) tels que `j - i <= k`, `triu` ceux tels que
  `j - i >= k` ; les autres valent 0.
- Le résultat est un **nouveau tenseur** de même forme et de même dtype, l'entrée
  n'est pas modifiée.
- Avec plus de 2 dimensions, la règle s'applique à **chaque matrice** formée par
  les deux dernières dimensions (batch).
- Une matrice rectangulaire est acceptée ; `k` peut sortir de la matrice
  (`k` très grand : `tril` garde tout, `triu` met tout à 0 ; `k` très négatif :
  l'inverse). Les valeurs extrêmes de `int64_t` sont sûres.
- Exemple, matrice 3x3 `0..8` : `tril(m, 0)` donne `[0 0 0; 3 4 0; 6 7 8]`, `triu(m, 1)`
  donne `[0 1 2; 0 0 5; 0 0 0]`. Le masque causal d'un transformer est
  `tril` d'une matrice de 1.

### linalg_outer

```c
tensor_t *linalg_outer(const tensor_t *a, const tensor_t *b);
```

- Pour deux vecteurs `a` (m éléments) et `b` (n éléments), renvoie la matrice `m x n` dont
  l'élément `[i][j]` vaut `a[i] * b[j]`. Elle est de rang 1.
- Avec des lots, `a` de forme `(..., m)` et `b` de forme `(..., n)` donnent `(..., m, n)` :
  chaque paire de vecteurs a sa matrice. Les dimensions de tête doivent être identiques
  (pas de diffusion).
- Le dtype du résultat est le dtype promu de `a` et `b` (`int32` et `float64` donnent
  `float64`). Pour un entier, le produit est exact tant qu'il tient dans le dtype.
- Un vecteur vide est permis : `m = 0` ou `n = 0` donne un tenseur vide.
- Exemple, `a = [1, 2, 3]`, `b = [10, 20]` : `[10 20; 20 40; 30 60]`.
- Utile pour le gradient d'une couche linéaire (`outer(grad_y, x)`) et les matrices de
  covariance.

### linalg_vander

```c
tensor_t *linalg_vander(const tensor_t *v, uint64_t n_cols, bool increasing);
```

- Pour chaque valeur `x` de `v`, une ligne de `n_cols` puissances : `x^0, x^1, ...,
  x^(n_cols-1)` si `increasing`, l'ordre inverse sinon (ordre de `numpy.vander`).
- `n_cols` est le degré du polynôme + 1 : avec `n_cols` égal à `n` la matrice est carrée
  (interpolation), plus petit elle sert à une régression polynomiale.
- `v` de forme `(..., n)` donne `(..., n, n_cols)` : chaque vecteur du lot a sa matrice.
- Le dtype de `v` est conservé ; pour un entier le résultat est exact tant qu'il tient
  dans le dtype (aucune détection de débordement).
- `n_cols = 0` et un vecteur vide sont permis et donnent un tenseur vide.
- Exemple, `v = [2, 3, 5]`, `n_cols = 3`, croissant : `[1 2 4; 1 3 9; 1 5 25]`.

## Erreurs

| Message | Cause |
| --- | --- |
| `linalg_eye: ndim must be greater or equal to 2` | moins de 2 dimensions |
| `linalg_diag: invalid tensor` | tenseur `NULL` ou incohérent |
| `linalg_diag: ndim must be 1 or 2` | 3 dimensions ou plus |
| `linalg_diag: k is too large` | `n + \|k\|` dépasse la capacité d'un `uint64_t` |
| `linalg_diagonal: ndim must be greater or equal to 2` | moins de 2 dimensions |
| `linalg_vander: ndim must be greater or equal to 1` | `v` est un scalaire |
| `linalg_outer: ndim must be greater or equal to 1` | `a` ou `b` est un scalaire |
| `linalg_outer: a and b must have the same batch shape` | nombre de dimensions ou dimensions de tête différents |
| `linalg_outer: ndim is equal to MAX_NDIM, ...` | pas de place pour la dimension du résultat |
| `linalg_outer: cannot promote the dtypes of a and b` | dtypes sans type commun |
| `linalg_vander: ndim is equal to MAX_NDIM, ...` | pas de place pour la dimension des colonnes |
| `linalg_tril: ndim must be greater or equal to 2` | moins de 2 dimensions (idem pour `linalg_triu`) |
| `linalg_tril: ...` | tenseur `NULL` ou incohérent : message de `tensor_usable` (idem pour `linalg_triu`) |

Les échecs d'allocation viennent de `tensor_zeros` et gardent son message.

## À savoir

- Ces fonctions sont exportées par `libfrost.so`, mais `include/main.h` ne
  déclare pas encore le module `linalg` : incluez son `proto.h`
  (`api/src/linalg/include/proto.h`) après `main.h`.
- Les autres fonctions de `linalg` (produits, normes, inverse, décompositions)
  ne sont pas encore écrites.
