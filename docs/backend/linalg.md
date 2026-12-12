---
title: Module linalg de libbackend : conception de l'algèbre linéaire
description: Conception du module linalg de libbackend en C : convention des matrices et du batch, construction de eye et diag, règles de découpage et état d'avancement.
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

**Diagonale principale seulement.** `linalg_diag` reçoit un paramètre `k` pour
rester compatible avec une future diagonale décalée, mais il est ignoré.

**Longueur d'une diagonale.** Pour une matrice y x x, c'est `min(y, x)`. Une
matrice rectangulaire n'a donc pas de diagonale plus longue que son petit côté.

## Fichiers

| Fichier | Contenu |
| --- | --- |
| `eye.c` | `linalg_eye` |
| `diag.c` | `linalg_diag`, et deux petites fonctions de calcul (`my_min`, `my_max`) |
| `gauss_jordan.c` | vide pour l'instant |
| `include/proto.h` | prototypes de toutes les fonctions prévues, écrites ou non |
| `include/struct.h` | structures du module, vide pour l'instant |

`proto.h` déclare aussi des fonctions qui ne sont pas encore écrites (`inv`,
`solve`, `qr`, `svd`…) : seules `linalg_eye` et `linalg_diag` existent.

## Erreurs

Chaque fonction vérifie ses arguments avant de créer quoi que ce soit, avec un
message `fonction: cause`. Si `tensor_zeros` échoue, son message est conservé tel
quel.

## Tests

`test_linalg_eye.c` et `test_linalg_diag.c` couvrent les dtypes, les matrices
carrées et rectangulaires, le batch, une entrée non contiguë et les erreurs.
