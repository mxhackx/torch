---
title: Dtypes de libtorch : X-macros et promotion
description: Les six types d'éléments de libtorch, leur définition unique par X-macro, les règles de promotion et de conversion entre types.
---
# Types d'éléments

## Une seule liste

`api/src/tensor/include/dtype_list.def` décrit chaque type une fois :

```c
X(DT_INT32, int32_t, int32, KIND_INT)
```

L'énumération et les tables de tailles, de familles et de noms sont générées à
partir de cette liste.

Les tables vivent dans `dtype.c` et `dtype_kind.c`. Les fonctions `dtype_*`
(`dtype_size`, `dtype_name`, `dtype_kind`, `dtype_is_*`, `dtype_promote`,
`dtype_can_cast`) sont des `static inline` de `api/src/tensor/include/macros.h` :
elles lisent ces tables sans coût d'appel et restent internes à la bibliothèque.

## Promotion

`dtype_promote` donne le type d'un résultat entre deux types. L'ordre est :

```
bool < uint8 < int32 < int64 < float32 < float64
```

Le résultat est le plus grand des deux. Ainsi `int64` et `float32` donnent
`float32`, avec une perte de précision possible.

La table repose sur l'ordre de l'énumération. Un `_Static_assert` arrête la
compilation si cet ordre change.

## Comparaison

La comparaison de deux éléments de dtypes différents passe par `apply_op` avec
une opération `CMP_*` (voir `operations.md`). Chaque élément est lu avec son
propre dtype puis converti vers le dtype promu : un résultat bool dit si la
comparaison est vraie. Un `NaN` n'est égal à rien, pas même à lui-même : seule
`CMP_NE` est vraie.

## Conversion

`dtype_can_cast(from, to)` est vrai quand la promotion des deux donne `to`.

## Dtype invalide

`dtype_size` retourne 0, `dtype_name` retourne `NULL`, et un message est écrit.
`dtype_promote` retourne -1, qui n'est la valeur d'aucun dtype.
