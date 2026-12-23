---
title: Gérer les erreurs de libtorch en C
description: Utiliser last_error et clear_error, comprendre les valeurs de retour et la liste des messages d'erreur des fonctions de libtorch.
---
# Gestion des erreurs

## Principe

Une fonction qui échoue le signale par sa valeur de retour (`NULL`, `false` ou
0) et écrit un message au format `fonction: cause`.

```c
tensor_t *t = tensor_new(1, NULL, DT_INT32);

if (!t)
    fprintf(stderr, "%s\n", last_error());
```

## Règles

- Lisez `last_error` **seulement après un échec** : un appel réussi n'efface
  pas le message précédent.
- Chaque thread a son propre message.
- Un message fait au plus 255 caractères.
- Le pointeur retourné reste le même : son contenu change à l'erreur suivante.

## Messages courants

| Message | Cause |
| --- | --- |
| `tensor_new: invalid ndim or shape (...)` | Plus de 8 dimensions, ou `shape` à `NULL` avec `ndim` non nul |
| `tensor_new: invalid dtype N` | Type inconnu |
| `tensor_new: shape too large, size overflows` | Taille impossible à représenter |
| `tensor_new: cannot allocate N bytes` | Mémoire insuffisante |
| `tensor_get: out is NULL` | Pas de zone de sortie |
| `tensor_get: tensor is empty` | Une dimension vaut 0 |
| `tensor_get: N indices given, tensor has M dims (or indices is NULL)` | Mauvais nombre d'indices, ou `indices` à `NULL` (même forme pour `tensor_set`) |
| `tensor_get: index I out of range for dim D of size S` | Indice hors limites |
| `tensor_set: value is NULL` | Pas de valeur à écrire |
| `tensor_set: tensor is empty` | Une dimension vaut 0 |
| `tensor_X: tensor is NULL` | Pointeur `NULL` passé à une fonction qui prend un tenseur (`tensor_get`, `ndim`, `dtype`, `unary`…) |
| `tensor_X: N dtype is invalid` | Dtype inconnu dans le tenseur ou en argument (`dtype_size`, `tensor_cast`…) |
| `<fonction>: tensor is NULL` | Pointeur `NULL` passé à une fonction |
| `<fonction>: tensor is not valid` | Tenseur marqué invalide |
| `tensor_is_valid: layout exceeds the storage (N bytes)` | Tenseur incohérent (storage, strides ou taille) |
| `tensor_add: a or b is not valid` | Un opérande est `NULL` ou invalide (même forme pour `sub`, `mul`, `div`, `mod`, `pow`) |
| `tensor_add: shape mismatch (ndim 1 and 2, or different sizes)` | Les deux tenseurs n'ont pas la même shape |
| `tensor_add_scalar: value is NULL` | Pointeur de valeur `NULL` (même forme pour les autres) |
| `tensor_div_scalar: integer division by zero` | Division ou modulo entier par un scalaire nul |
| `tensor_add_broadcast: tensor is NULL` | Opérande `NULL` ou invalide d'une variante `_broadcast` (même forme pour les autres) |
| `tensor_broadcast_shape: sizes 3 and 4 are incompatible` | Les shapes ne sont pas compatibles pour la diffusion |
| `tensor_equal: a or b is not valid` | Comparaison avec un opérande invalide (même forme pour les cinq autres) |
| `tensor_equal: shape mismatch (ndim 1 and 2, or different sizes)` | Comparaison de shapes différentes |
| `tensor_zero: tensor is NULL` | Utilitaire appelé sur un tenseur `NULL` (aussi `storage_offset`, `is_view`, `print`, `swap`, `aliases`) |
| `tensor_reshape: shape incompatible with N elements` | La shape demandée ne contient pas le même nombre d'éléments |
| `tensor_transpose: dims A and B, tensor has N dims` | Dimension inexistante |
| `tensor_permute: invalid or repeated dim D at position P` | `dims` n'est pas une permutation |
| `tensor_unsqueeze: cannot insert dim D into N dims (max 8)` | Position invalide ou 8 dimensions déjà |
| `tensor_narrow: start S and length L out of range for size N` | Portion hors limites |
| `tensor_slice: invalid dim D (tensor has N) or step P (must be positive)` | Dimension ou pas invalide |
| `tensor_cast: invalid tensor or dtype N` | Tenseur ou dtype invalide |
| `tensor_allclose: shape mismatch or negative tolerance` | Shapes différentes ou tolérance négative |
| `tensor_broadcast_shape: sizes A and B are incompatible` | Shapes non diffusables |
| `tensor_expand: cannot expand dim D to S` | Seule une dimension de taille 1 s'étend (aussi `broadcast_to`) |
| `tensor_sum: axis A out of range for N dims` | Axe inexistant (toutes les réductions) |
| `tensor_mean: dtype int32 is not a float, use tensor_cast first` | Moyenne d'entiers refusée |
| `tensor_max: axis A is empty` | Aucun élément à comparer (aussi `min`, `argmax`, `argmin`) |
| `tensor_matmul: inner sizes differ (A and B)` | Tailles incompatibles (aussi `tensor_dot`) |
| `tensor_dot: expects 1 dim, got A and B` | `dot` réservé aux vecteurs |
| `tensor_div: integer division by zero` | Division ou modulo entier par zéro (`div`, `mod`) |
| `tensor_neg: tensor is NULL` | Opérande unaire `NULL` (même forme pour `abs`, `log`, `exp`, `sqrt`) |
| `tensor_custom_binary_op: fns->i and fns->f must not be NULL` | Fonction manquante dans `fns` (aussi pour `tensor_custom_unary_op`) |
| `tensor_custom_binary_op: invalid operation N (...)` | `fns` à `NULL` pour une opération personnalisée |
