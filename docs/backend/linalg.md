---
title: Module linalg de libfrost : conception de l'algèbre linéaire
description: Conception du module linalg de libfrost en C : convention des matrices et du batch, construction de eye et diag, règles de découpage et état d'avancement.
---
# Module linalg

## Rôle

`linalg` regroupe les opérations d'algèbre linéaire. Il s'appuie sur `tensor`
(création, strides, accès) et sur `error`. Il ne touche pas directement au
storage, sauf pour écrire les éléments d'un tenseur qu'il vient de créer.

## Choix

**Matrice = deux dernières dimensions.** Le module suit l'ordre `(z, y, x)` du
projet : `y` et `x` forment la matrice, les dimensions précédentes sont un batch.
Cette règle est la même que celle de NumPy (`(..., M, N)`) et permet de gérer
plus tard un lot de matrices sans changer les signatures.

**Création à zéro, puis écriture.** `linalg_eye` et `linalg_diag` créent leur
résultat avec `tensor_zeros`, puis écrivent seulement les éléments non nuls. Un
élément est lu ou écrit par son décalage en octets (`tensor_byte_offset`), ce qui
fonctionne aussi pour une entrée non contiguë.

**Valeur écrite selon le dtype.** `linalg_eye` écrit le 1 avec
`tensor_store_value`, qui choisit le bon type : un 1 en `float64` n'a pas les
mêmes octets qu'un 1 en `int64`.

**Diagonale décalée.** `k` devient une ligne et une colonne de départ
(`r0 = max(-k, 0)`, `c0 = max(k, 0)`), calculées en non signé pour que
`INT64_MIN` ne déborde pas. L'élément `i` est lu en `(i + r0, i + c0)`.

**Longueur d'une diagonale.** Pour une matrice y x x, c'est `min(y - r0, x - c0)`, ou 0 si
la diagonale sort de la matrice.

## Fichiers

| Fichier | Contenu |
| --- | --- |
| `eye.c` | `linalg_eye` |
| `diag.c` | `linalg_diag`, `linalg_diagonal`, deux petites fonctions de calcul (`my_min`, `my_max`) et des fonctions `static` pour `k` |
| `tril.c` | `linalg_tril`, `linalg_triu` et deux fonctions `static` de test d'appartenance (`tri_below`, `tri_above`) plus `tri_build`, commune aux deux |
| `outer.c` | `linalg_outer`, `outer_row` (une ligne du résultat) et `outer_check` (validation des opérandes) |
| `vander.c` | `linalg_vander`, `vander_row` (une ligne de puissances par valeur) et `vander_column` |
| `gauss_jordan.c` | vide pour l'instant |
| `include/proto.h` | prototypes de toutes les fonctions prévues, écrites ou non |
| `include/struct.h` | structures du module, vide pour l'instant |

`proto.h` déclare aussi des fonctions qui ne sont pas encore écrites (`inv`,
`solve`, `qr`, `svd`…) : seules `linalg_eye`, `linalg_diag`, `linalg_diagonal`, `linalg_tril`, `linalg_triu` et `linalg_vander` et `linalg_outer` existent.

**Triangulaires.** `tril` et `triu` partagent `tri_build` : un tenseur créé à zéro, puis
copie des éléments gardés en parcourant tout le tenseur avec `tensor_next_index`. Seuls les
deux derniers indices décident, donc le batch et les entrées non contiguës marchent sans
cas particulier. La comparaison `j - i <= k` se fait en non signé par cas de signe, pour
qu'aucune valeur de `k` (même `INT64_MIN`) ne déborde.

**Vandermonde.** Le résultat a une dimension de plus que `v` ; on parcourt `v` avec
`tensor_next_index(v, ...)` et, pour chaque élément, on recopie ses indices puis on ajoute
l'indice de colonne pour obtenir l'offset de sortie. La puissance 0 passe par `apply_op`
(`OP_POW`) ; chaque puissance suivante est la précédente multipliée par `x` (`OP_MUL`), comme
`numpy.vander` : 2 fois plus rapide qu'un `pow` par case (190 ms contre 375 ms pour 1 million de valeurs et
10 colonnes en `float64`) et toujours exact en entiers. Les exposants se calculent toujours
dans l'ordre croissant, seule la colonne d'écriture dépend de `increasing`. Piège évité : les offsets de `v` et du résultat
ne se mélangent pas, leurs strides diffèrent.

**Produit extérieur.** `linalg_outer` parcourt les éléments de `a` avec `tensor_next_index` ;
pour chacun, `outer_row` écrit toute la ligne `a[..., i] * b[..., j]` avec `apply_op`
(`OP_MUL`), donc le dtype promu, les entrées non contiguës et tous les dtypes sont gérés
sans code par type. Les indices de `a`, de `b` et du résultat sont construits séparément :
leurs dernières dimensions et leurs strides diffèrent. Mesure : 16 ms pour 2000 x 2000 en
`float64`, contre 4,3 ms pour NumPy et 3,6 ms pour PyTorch ; une boucle typée (comme le bloc
rapide de `vander`) comblerait l'écart.

## Erreurs

Chaque fonction vérifie ses arguments avant de créer quoi que ce soit, avec un
message `fonction: cause`. Si `tensor_zeros` échoue, son message est conservé tel
quel.

## Tests

`test_linalg_eye.c`, `test_linalg_diag.c`, `test_linalg_diagonal.c`, `test_linalg_diag_k.c` et `test_linalg_tril.c` (18 tests, dont un comparé à NumPy) `test_linalg_vander.c` (9 tests comparés à NumPy) et `test_linalg_outer.c` (9 tests, dont des lots comparés à NumPy) couvrent les dtypes, les matrices
carrées et rectangulaires, le batch, une entrée non contiguë et les erreurs.
