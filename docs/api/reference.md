---
title: Référence de l'API C de libbackend
description: Signatures, paramètres et valeurs de retour des fonctions publiques de libbackend : tensor_new, tensor_get, tensor_numel et les erreurs.
---
# Référence de l'API

La bibliothèque exporte les 9 fonctions ci-dessous. Les messages d'échec sont
décrits dans [Gestion des erreurs](erreurs.md).

## Types

Un tenseur est manipulé par un pointeur `tensor_t *`.

| dtype | Type C | Octets |
| --- | --- | --- |
| `DT_BOOL` | `uint8_t` | 1 |
| `DT_UINT8` | `uint8_t` | 1 |
| `DT_INT32` | `int32_t` | 4 |
| `DT_INT64` | `int64_t` | 8 |
| `DT_FLOAT32` | `float` | 4 |
| `DT_FLOAT64` | `double` | 8 |

`MAX_NDIM` vaut 8.

## Ordre des dimensions

`shape` et `indices` se lisent dans l'ordre **(z, y, x)** : la dimension la plus
externe d'abord, x en dernier.

| ndim | Ordre | Exemple `shape` |
| --- | --- | --- |
| 1 | (x) | `{4}` : 4 valeurs |
| 2 | (y, x) | `{3, 4}` : 3 lignes de 4 colonnes |
| 3 | (z, y, x) | `{2, 3, 4}` : 2 plans de 3 lignes et 4 colonnes |

Au-delà de 3 dimensions, les nouvelles s'ajoutent à gauche. Les éléments voisins
en x sont contigus en mémoire.

## tensor_new

```c
tensor_t *tensor_new(uint8_t ndim, const uint64_t *shape,
    size_t shape_len, dtype_t dtype);
```

Crée un tenseur contigu, en ordre ligne (row-major).

- `ndim` : nombre de dimensions, de 0 à 8. Avec 0, le tenseur est un scalaire.
- `shape` : taille de chaque dimension. Peut être `NULL` si `ndim` vaut 0.
- `shape_len` : longueur de `shape`, égale à `ndim`.
- `dtype` : type des éléments.

Retourne le tenseur, ou `NULL` en cas d'échec. Les données ne sont pas
initialisées. Une dimension de taille 0 donne un tenseur vide.

## tensor_release

```c
void tensor_release(tensor_t *tensor);
```

Libère le tenseur. Les données sont libérées quand plus aucun tenseur ne les
utilise. `NULL` est accepté et ignoré.

## tensor_get

```c
bool tensor_get(const tensor_t *tensor, const int64_t *indices,
    size_t indices_len, void *out);
```

Copie un élément dans `out`.

- `indices` : un indice par dimension. Un indice négatif compte depuis la fin :
  `-1` désigne le dernier élément. `NULL` est accepté pour un scalaire.
- `indices_len` : égal au nombre de dimensions du tenseur.
- `out` : zone d'au moins la taille d'un élément.

Retourne `true` en cas de succès. En cas d'échec, `out` n'est pas modifié.

**Problème connu :** `tensor_get` et `tensor_is_valid` plantent (division par
zéro) si une dimension vaut 1.

## tensor_numel

```c
size_t tensor_numel(const tensor_t *tensor);
```

Retourne le nombre d'éléments (1 pour un scalaire). Retourne 0 pour un tenseur
vide et aussi en cas d'erreur : appelez `clear_error` avant, puis
`last_error`, pour les distinguer.

## tensor_shape

```c
const uint64_t *tensor_shape(const tensor_t *tensor);
```

Retourne le tableau des tailles, valable tant que le tenseur existe, ou `NULL`
si `tensor` est `NULL`.

## tensor_is_empty

```c
bool tensor_is_empty(const tensor_t *tensor);
```

Retourne `true` si une dimension vaut 0. Retourne `false` sinon, et aussi si le
tenseur est invalide (un message d'erreur est alors écrit).

## tensor_is_valid

```c
bool tensor_is_valid(const tensor_t *tensor);
```

Vérifie la cohérence du tenseur : nombre de dimensions, dtype, présence des
données, et layout contenu dans la zone mémoire.

## last_error et clear_error

```c
const char *last_error(void);
void clear_error(void);
```

`last_error` retourne le dernier message du thread courant, ou une chaîne vide.
`clear_error` l'efface.
