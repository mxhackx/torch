---
title: Référence de l'API C de libfrost
description: Signatures, paramètres et valeurs de retour des fonctions publiques de libfrost : tensor_new, tensor_get, tensor_numel et les erreurs.
---
# Référence de l'API

La bibliothèque exporte les 78 fonctions ci-dessous. Les messages d'échec sont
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
    dtype_t dtype);
```

Crée un tenseur contigu, en ordre ligne (row-major).

- `ndim` : nombre de dimensions, de 0 à 8. Avec 0, le tenseur est un scalaire.
- `shape` : taille de chaque dimension. Peut être `NULL` si `ndim` vaut 0.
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

## tensor_set

```c
bool tensor_set(tensor_t *tensor, const int64_t *indices,
    size_t indices_len, const void *value);
```

Écrit un élément. Les paramètres sont ceux de `tensor_get`, avec `value` à la
place de `out` : une zone de la taille d'un élément.

Retourne `true` en cas de succès. En cas d'échec, le tenseur n'est pas modifié.
L'écriture est visible par tous les tenseurs qui partagent le même storage.

## tensor_view

```c
tensor_t *tensor_view(const tensor_t *tensor, uint8_t ndim,
    const uint64_t *shape, const uint64_t *strides,
    size_t offset);
```

Crée une vue : un nouveau tenseur qui partage le storage de `tensor`, sans
copier les données. `shape` est dans l'ordre (z, y, x), `strides` et `offset`
sont en éléments. `strides` peut être `NULL` si `ndim` vaut 0.

Retourne la vue, ou `NULL` si les arguments sont invalides ou si la vue
dépasse le storage. Libérer avec `tensor_release` : le storage reste vivant
tant qu'une vue l'utilise.

**Limite :** `offset` est compté depuis le début du storage, pas depuis le
premier élément de `tensor`.

## Créer avec des valeurs

```c
tensor_t *tensor_empty(uint8_t ndim, const uint64_t *shape,
    dtype_t dtype);
tensor_t *tensor_zeros(uint8_t ndim, const uint64_t *shape,
    dtype_t dtype);
tensor_t *tensor_ones(uint8_t ndim, const uint64_t *shape,
    dtype_t dtype);
tensor_t *tensor_full(uint8_t ndim, const uint64_t *shape,
    dtype_t dtype, const void *value);
tensor_t *tensor_from_data(const void *data, size_t data_nbytes, uint8_t ndim,
    const uint64_t *shape, dtype_t dtype);
```

Les paramètres `ndim`, `shape` et `dtype` sont ceux de
`tensor_new`. Chaque fonction retourne le tenseur, ou `NULL` en cas d'échec.

| Fonction | Contenu du tenseur |
| --- | --- |
| `tensor_empty` | Non initialisé (équivalent de `tensor_new`) |
| `tensor_zeros` | Des zéros |
| `tensor_ones` | Des uns, au format du dtype (`1.0` pour un flottant) |
| `tensor_full` | `value` partout : une zone de la taille d'un élément |
| `tensor_from_data` | Une copie de `data`, en ordre ligne |

Pour `tensor_from_data`, `data_nbytes` doit être égal à la taille du tenseur,
sinon la fonction échoue. Un tenseur vide accepte `data` à `NULL`.

## tensor_clone

```c
tensor_t *tensor_clone(const tensor_t *tensor);
```

Crée une copie indépendante : même `ndim`, `dtype`, `shape`, `strides` et
`offset` que la source, contiguë ou non, vue comprise. Le storage est une copie
de celui de la source : modifier l'un ne modifie pas l'autre. Retourne `NULL`
en cas d'échec.

Une vue clonée emporte tout le storage de sa source, pas seulement ses propres
éléments. Pour une copie compacte, il faudra `tensor_contiguous`.

## tensor_copy

```c
bool tensor_copy(tensor_t *dst, const tensor_t *src);
```

Copie les éléments de `src` dans `dst`, sans rien allouer. La copie suit
l'ordre logique (z, y, x) : `src` et `dst` peuvent avoir des strides et des
offsets différents (contigu vers non contigu, et inversement). Sur une vue,
seuls les éléments de la vue sont écrits.

Retourne `true` en cas de succès. Elle échoue, sans rien écrire, si :

- un des deux tenseurs est invalide ;
- les `dtype` diffèrent (aucune conversion) ;
- les `shape` diffèrent ;
- `src` et `dst` partagent un storage et leurs plages d'octets se chevauchent.
  Le test est prudent : deux moitiés de colonnes d'un même tenseur sont
  refusées, deux moitiés de lignes sont acceptées.

Copier un tenseur sur lui-même ne fait rien.

## Opérations binaires

Guide complet, dtypes et valeurs limites : [Opérations sur les tenseurs](operations.md).

```c
tensor_t *tensor_add(const tensor_t *a, const tensor_t *b);
tensor_t *tensor_sub(const tensor_t *a, const tensor_t *b);
tensor_t *tensor_mul(const tensor_t *a, const tensor_t *b);
tensor_t *tensor_div(const tensor_t *a, const tensor_t *b);
tensor_t *tensor_mod(const tensor_t *a, const tensor_t *b);
tensor_t *tensor_pow(const tensor_t *base, const tensor_t *exponent);
tensor_t *tensor_maximum(const tensor_t *a, const tensor_t *b);
tensor_t *tensor_minimum(const tensor_t *a, const tensor_t *b);
```

Appliquent l'opération à `a` et `b` élément par élément et retournent un
nouveau tenseur contigu. Les deux opérandes ne sont pas modifiés.

- `a` et `b` doivent avoir la même `shape` : l'opération ne diffuse pas d'elle-même (voir `tensor_broadcast`).
  Leurs strides, leurs offsets et leurs `dtype` peuvent différer.
- Le résultat prend le dtype promu : `int32` + `float32` donne `float32`.
- Sur des booléens, `tensor_add` vaut `true` si l'un des deux est vrai.
- Une opération entière qui déborde revient à zéro (modulo 2^64), sans erreur.
- `tensor_div` et `tensor_mod` : un diviseur entier nul est une erreur ; en
  flottant le résultat est `inf` ou `NaN`. Les divisions entières tronquent
  vers zéro, et `tensor_mod` donne un reste de même signe que `a`.
- `tensor_pow` : un exposant entier négatif donne `0`, sauf pour une base de
  `1` ou de `-1`.

Retourne `NULL`, avec un message du type `tensor_sub: a or b is not valid` ou
`tensor_mul: shape mismatch ...`, si un tenseur est invalide ou si les `shape`
diffèrent.

## Comparaisons

```c
tensor_t *tensor_equal(const tensor_t *a, const tensor_t *b);
tensor_t *tensor_not_equal(const tensor_t *a, const tensor_t *b);
tensor_t *tensor_greater(const tensor_t *a, const tensor_t *b);
tensor_t *tensor_less(const tensor_t *a, const tensor_t *b);
tensor_t *tensor_greater_equal(const tensor_t *a, const tensor_t *b);
tensor_t *tensor_less_equal(const tensor_t *a, const tensor_t *b);
```

Comparent `a` et `b` élément par élément et retournent un nouveau tenseur
`DT_BOOL` contigu.

- `a` et `b` doivent avoir la même `shape`. Leurs strides, offsets et `dtype`
  peuvent différer ; la comparaison se fait dans le dtype promu.
- Avec un `NaN`, seul `tensor_not_equal` vaut vrai.

Retourne `NULL`, avec un message du type `tensor_less: shape mismatch ...`, si
un tenseur est invalide ou si les `shape` diffèrent.

## Opérations unaires

```c
tensor_t *tensor_neg(const tensor_t *tensor);
tensor_t *tensor_abs(const tensor_t *tensor);
tensor_t *tensor_log(const tensor_t *tensor);
tensor_t *tensor_exp(const tensor_t *tensor);
tensor_t *tensor_sqrt(const tensor_t *tensor);
tensor_t *tensor_square(const tensor_t *tensor);
tensor_t *tensor_sign(const tensor_t *tensor);
```

Appliquent l'opération à chaque élément et retournent un nouveau tenseur
contigu.

- `tensor_neg`, `tensor_abs`, `tensor_square` et `tensor_sign` gardent le dtype. `tensor_sign` donne -1, 0 ou 1 (`NaN` reste `NaN`). `abs(INT64_MIN)` reste
  `INT64_MIN`, et `tensor_neg` sur un booléen ne change rien.
- `tensor_log`, `tensor_exp` et `tensor_sqrt` donnent un `float32` pour un
  entier ou un booléen, et gardent `float32` ou `float64` pour un flottant.
- `log(0)` vaut `-inf`, `log` et `sqrt` d'un nombre négatif valent `NaN`
  (comme PyTorch).

Retourne `NULL`, avec un message `tensor_log: tensor is NULL`, si le
tenseur est invalide.

## Opérations personnalisées

```c
typedef struct binary_fns { int64_t (*i)(int64_t, int64_t); double (*f)(double, double); } binary_fns_t;
typedef struct unary_fns  { int64_t (*i)(int64_t);          double (*f)(double); }          unary_fns_t;

tensor_t *tensor_custom_binary_op(const tensor_t *a, const tensor_t *b, const binary_fns_t *fns);
tensor_t *tensor_custom_unary_op(const tensor_t *tensor, const unary_fns_t *fns);
```

Appliquent vos propres fonctions : `fns->i` pour les éléments entiers (bool,
`uint8`, `int32`, `int64`, reçus en `int64_t`) et `fns->f` pour les flottants
(reçus en `double`). Les règles de `shape` et de dtype sont celles des
opérations binaires ; l'opération unaire garde le dtype de l'entrée.

```c
static int64_t max_i(int64_t x, int64_t y) { return x > y ? x : y; }
static double max_f(double x, double y) { return x > y ? x : y; }

const binary_fns_t fns = {max_i, max_f};
tensor_t *r = tensor_custom_binary_op(a, b, &fns);
```

Retourne `NULL` si un tenseur est invalide, si les `shape` diffèrent, ou si
`fns`, `fns->i` ou `fns->f` est `NULL`.

## tensor_fill

```c
bool tensor_fill(tensor_t *tensor, const void *value);
```

Écrit `value` dans tous les éléments. Sur une vue, seuls les éléments de la vue
sont modifiés. Retourne `true` en cas de succès.

## Changer de forme

```c
tensor_t *tensor_reshape(const tensor_t *tensor, uint8_t ndim, const int64_t *shape);
tensor_t *tensor_transpose(const tensor_t *tensor, uint8_t dim0, uint8_t dim1);
tensor_t *tensor_permute(const tensor_t *tensor, const uint8_t *dims);
tensor_t *tensor_unsqueeze(const tensor_t *tensor, uint8_t dim);
tensor_t *tensor_squeeze(const tensor_t *tensor);
tensor_t *tensor_slice(const tensor_t *tensor, uint8_t dim, int64_t start,
    int64_t stop, int64_t step);
tensor_t *tensor_narrow(const tensor_t *tensor, uint8_t dim, int64_t start,
    int64_t length);
```

Chaque fonction retourne un nouveau tenseur, à libérer avec `tensor_release`,
ou `NULL` en cas d'échec. Sauf indication, c'est une **vue** : le storage est
partagé, une écriture se voit des deux côtés.

| Fonction | Résultat |
| --- | --- |
| `tensor_reshape` | Mêmes éléments, autre shape ; une dimension peut valoir `-1`. Vue si la source est contiguë, **copie** sinon |
| `tensor_transpose` | Deux dimensions échangées |
| `tensor_permute` | Dimensions dans l'ordre de `dims` (`ndim` indices, sans répétition) |
| `tensor_unsqueeze` | Une dimension de taille 1 ajoutée en position `dim` |
| `tensor_squeeze` | Toutes les dimensions de taille 1 retirées |
| `tensor_narrow` | `length` éléments à partir de `start` (négatif : depuis la fin) |
| `tensor_slice` | `[start, stop)` avec un pas ; les bornes suivent les règles de Python |

**Limites :** le pas de `tensor_slice` doit être positif. Un résultat vide de
`tensor_slice` ou `tensor_narrow` ne partage pas le storage.

## Copie et conversion

```c
tensor_t *tensor_contiguous(const tensor_t *tensor);
bool tensor_make_contiguous(tensor_t *tensor);
tensor_t *tensor_cast(const tensor_t *tensor, dtype_t dtype);
bool tensor_allclose(const tensor_t *a, const tensor_t *b, double rtol, double atol);
```

| Fonction | Effet |
| --- | --- |
| `tensor_contiguous` | Version contiguë : partage le storage si la source l'est déjà, copie sinon |
| `tensor_make_contiguous` | Rend le tenseur lui-même contigu ; s'il est copié, il ne partage plus ses données |
| `tensor_cast` | Copie dans un autre dtype. Flottant vers entier : troncature, bornes saturées, `NaN` donne 0. Vers `bool` : vrai si non nul |
| `tensor_allclose` | `true` si `abs(a - b) <= atol + rtol * abs(b)` partout ; un `NaN` n'est proche de rien |

## Diffusion (broadcast)

```c
bool tensor_broadcast_shape(uint8_t ndim_a, const int64_t *shape_a,
    uint8_t ndim_b, const int64_t *shape_b,
    uint8_t *out_ndim, int64_t *out_shape);
tensor_t *tensor_expand(const tensor_t *tensor, uint8_t ndim, const int64_t *shape);
tensor_t *tensor_broadcast_to(const tensor_t *tensor, uint8_t ndim, const int64_t *shape);
bool tensor_broadcast(const tensor_t *a, const tensor_t *b,
    tensor_t **out_a, tensor_t **out_b);
```

Les dimensions sont alignées à droite et une dimension de taille 1 s'étend.
Les vues obtenues ne copient rien (stride 0) : écrire dans une dimension étendue
modifie toutes ses répétitions. `out_shape` doit contenir `MAX_NDIM` cases.

Les opérations de base (`tensor_add`, comparaisons…) **ne diffusent pas toutes
seules**. Pour les six opérations arithmétiques, les variantes
`tensor_<op>_broadcast(a, b)` le font : `(2, 3)` avec `(3)`, `(n, 3)` avec
`(n, 1)`. Un poids par ligne d'une matrice `(n, 3)` doit avoir la shape `(n, 1)`.
Pour les autres, ou à la main :

```c
tensor_t *x = NULL;
tensor_t *y = NULL;
tensor_t *sum = NULL;

if (tensor_broadcast(a, b, &x, &y))
    sum = tensor_add(x, y);
tensor_release(x);
tensor_release(y);
```

## Opérations avec un nombre

```c
tensor_t *tensor_add_scalar(const tensor_t *tensor, const void *value, dtype_t dtype);

int32_t two = 2;
tensor_t *doubled = tensor_mul_scalar(t, &two, DT_INT32);   /* t int32 : reste int32 */
```

`tensor_add_scalar`, `tensor_sub_scalar`, `tensor_mul_scalar`,
`tensor_div_scalar`, `tensor_mod_scalar` et `tensor_pow_scalar` calculent
« tenseur op nombre » et rendent un nouveau tenseur. `value` pointe sur un
nombre du dtype donné, comme pour `tensor_fill`. Le résultat prend le dtype
promu : un `int32` avec un `int32` reste `int32`, avec un `float64` il devient
`float64`. Une division ou un modulo entier par zéro est une erreur.

## Réductions

```c
tensor_t *tensor_sum(const tensor_t *tensor, int axis, bool keepdim);
tensor_t *tensor_mean(const tensor_t *tensor, int axis, bool keepdim);
tensor_t *tensor_max(const tensor_t *tensor, int axis, bool keepdim);
tensor_t *tensor_min(const tensor_t *tensor, int axis, bool keepdim);
tensor_t *tensor_argmax(const tensor_t *tensor, int axis, bool keepdim);
tensor_t *tensor_argmin(const tensor_t *tensor, int axis, bool keepdim);
```

Réduisent la dimension `axis` (négatif : depuis la fin). Avec `keepdim`, elle
reste avec une taille de 1.

| Fonction | Dtype du résultat | Axe vide |
| --- | --- | --- |
| `tensor_sum` | `int64` pour les entiers et `bool`, sinon celui de l'entrée | 0 |
| `tensor_mean` | celui de l'entrée, **flottants seulement** | `NaN` |
| `tensor_max`, `tensor_min` | celui de l'entrée ; un `NaN` l'emporte | erreur |
| `tensor_argmax`, `tensor_argmin` | `int64`, première position | erreur |

Pour réduire tout le tenseur, mettez-le d'abord à plat avec `tensor_reshape`.

## Produits

```c
tensor_t *tensor_dot(const tensor_t *a, const tensor_t *b);
tensor_t *tensor_matmul(const tensor_t *a, const tensor_t *b);
```

`tensor_dot` prend deux vecteurs de même taille et rend un scalaire.
`tensor_matmul` accepte des vecteurs et des matrices (pas de lots à plus de
2 dimensions). Le résultat prend le dtype promu.

## Utilitaires

```c
bool tensor_zero(tensor_t *tensor);
int64_t tensor_storage_offset(const tensor_t *tensor);
bool tensor_is_view(const tensor_t *tensor);
bool tensor_same_storage(const tensor_t *a, const tensor_t *b);
bool tensor_aliases(const tensor_t *a, const tensor_t *b);
bool tensor_equal_exact(const tensor_t *a, const tensor_t *b);
void tensor_swap(tensor_t *a, tensor_t *b);
void tensor_print(const tensor_t *tensor);
```

| Fonction | Effet |
| --- | --- |
| `tensor_zero` | Met tous les éléments à 0 ; sur une vue, seulement les siens |
| `tensor_storage_offset` | Position du premier élément dans le storage, en éléments ; -1 en cas d'erreur |
| `tensor_is_view` | `true` si l'offset n'est pas nul, si le tenseur n'est pas contigu ou ne couvre pas tout le storage |
| `tensor_same_storage` | `true` si les deux tenseurs partagent le storage |
| `tensor_aliases` | `true` si leurs plages d'octets se chevauchent (test prudent) |
| `tensor_equal_exact` | `true` si dtype, shape et valeurs sont identiques ; un `NaN` n'est égal à rien |
| `tensor_swap` | Échange les contenus des deux tenseurs, sans copier de données |
| `tensor_print` | Écrit sur la sortie standard, par exemple `tensor([[1, 2], [3, 4]], dtype=int32)` |

**Limites :** `tensor_is_view` ne reconnaît pas une vue qui couvre tout le
storage dans l'ordre. `tensor_print` affiche tous les éléments, sans abréviation.

Un argument invalide écrit un message du type `tensor_zero: tensor is NULL` ;
les fonctions à deux résultats possibles retournent alors `false`.

## Propriétés d'un tenseur

`tensor_t` est un type **opaque** : on ne lit ni n'écrit ses champs (`t->ndim`
ne compile pas), on passe par les fonctions ci-dessous.

```c
void *tensor_data(tensor_t *tensor);
uint8_t tensor_ndim(const tensor_t *tensor);
const int64_t *tensor_strides(const tensor_t *tensor);
size_t tensor_nbytes(const tensor_t *tensor);
size_t tensor_itemsize(const tensor_t *tensor);
dtype_t tensor_dtype(const tensor_t *tensor);
bool tensor_is_contiguous(const tensor_t *tensor);
uint64_t tensor_offset(const tensor_t *tensor);
const void *tensor_const_data(const tensor_t *tensor);
```

| Fonction | Retourne |
| --- | --- |
| `tensor_data` | Les données, ou `NULL` pour un tenseur vide ou invalide |
| `tensor_ndim` | Le nombre de dimensions |
| `tensor_strides` | Le pas de chaque dimension, en éléments |
| `tensor_nbytes` | La taille des données en octets |
| `tensor_itemsize` | La taille d'un élément en octets |
| `tensor_dtype` | Le type des éléments |
| `tensor_is_contiguous` | `true` si les éléments sont rangés d'un seul bloc |
| `tensor_offset` | La position du premier élément dans le storage, en éléments |
| `tensor_const_data` | Le premier élément en lecture seule (offset pris en compte), ou `NULL` |

**Problème connu :** pour un tenseur invalide, ces fonctions écrivent un message
mais retournent une valeur qui ne permet pas de le reconnaître. Appelez
`clear_error` avant, puis lisez `last_error`.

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
