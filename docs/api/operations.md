---
title: Opérations sur les tenseurs avec libtorch : calcul, dtypes et fonctions personnalisées
description: Additionner, soustraire, multiplier, diviser, élever à une puissance, calculer log, exp et sqrt élément par élément en C avec libtorch, comprendre le dtype du résultat et définir ses propres opérations.
---
# Opérations sur les tenseurs

Toutes les opérations travaillent **élément par élément** et retournent un
**nouveau tenseur contigu**. Les opérandes ne sont jamais modifiés. Libérez
chaque résultat avec `tensor_release`.

## Exemple complet

```c
#include "main.h"

static int64_t max_i(int64_t x, int64_t y) { return x > y ? x : y; }
static double max_f(double x, double y) { return x > y ? x : y; }

int main(void)
{
    const uint64_t shape[1] = {3};
    const float a[3] = {1.0f, 4.0f, 9.0f};
    const float b[3] = {3.0f, 2.0f, 1.0f};
    const binary_fns_t fns = {max_i, max_f};
    tensor_t *x = tensor_from_data(a, sizeof(a), 1, shape, DT_FLOAT32);
    tensor_t *y = tensor_from_data(b, sizeof(b), 1, shape, DT_FLOAT32);
    tensor_t *sum = tensor_add(x, y);                         /* 4 6 10 */
    tensor_t *root = tensor_sqrt(x);                          /* 1 2 3  */
    tensor_t *big = tensor_custom_binary_op(x, y, &fns);      /* 3 4 9  */
    tensor_t *bad = tensor_add(x, NULL);                      /* NULL   */

    if (!bad)
        fprintf(stderr, "%s\n", last_error());
    /* ... lire les résultats avec tensor_get, puis libérer les cinq tenseurs ... */
    return 0;
}
```

Le message affiché est `tensor_add: a or b is not valid`.

## Les fonctions

| Famille | Fonctions | Forme |
| --- | --- | --- |
| Binaires | `tensor_add`, `tensor_sub`, `tensor_mul`, `tensor_div`, `tensor_mod`, `tensor_pow`, `tensor_maximum`, `tensor_minimum` | `(a, b)` |
| Avec un nombre | `tensor_add_scalar`, `tensor_sub_scalar`, `tensor_mul_scalar`, `tensor_div_scalar`, `tensor_mod_scalar`, `tensor_pow_scalar`, `tensor_maximum_scalar`, `tensor_minimum_scalar` | `(tensor, value, dtype)` |
| Avec diffusion | `tensor_add_broadcast`, `tensor_sub_broadcast`, `tensor_mul_broadcast`, `tensor_div_broadcast`, `tensor_mod_broadcast`, `tensor_pow_broadcast`, `tensor_maximum_broadcast`, `tensor_minimum_broadcast` | `(a, b)` |
| Unaires | `tensor_neg`, `tensor_abs`, `tensor_log`, `tensor_exp`, `tensor_sqrt`, `tensor_square`, `tensor_sign` | `(tensor)` |
| Comparaisons | `tensor_equal`, `tensor_not_equal`, `tensor_greater`, `tensor_less`, `tensor_greater_equal`, `tensor_less_equal` | `(a, b)` |
| Personnalisées | `tensor_custom_binary_op`, `tensor_custom_unary_op` | `(a, b, fns)` et `(tensor, fns)` |

Signatures et détails : [Référence de l'API](reference.md).

## Conditions sur les opérandes

- Les deux tenseurs d'une opération binaire doivent avoir **la même shape**.
  Les opérations de base ne diffusent pas d'elles-mêmes : utilisez les
  variantes `_broadcast` (par exemple `tensor_mul_broadcast`, qui accepte `(2, 3)`
  avec `(3)`), ou `tensor_broadcast` d'abord.
- Leurs `dtype`, leurs strides et leurs offsets peuvent différer : une vue
  transposée est acceptée.
- Un tenseur vide donne un résultat vide, un scalaire (0 dimension) donne un
  scalaire.

## Dtype du résultat

**Opérations binaires** : le dtype promu, dans l'ordre
`bool < uint8 < int32 < int64 < float32 < float64`.

| `a` | `b` | Résultat |
| --- | --- | --- |
| `int32` | `int32` | `int32` |
| `int32` | `float32` | `float32` |
| `int64` | `float32` | `float32` |
| `uint8` | `float64` | `float64` |

**Opérations unaires** :

| Opération | Entrée `bool`, `uint8`, `int32`, `int64` | Entrée `float32` ou `float64` |
| --- | --- | --- |
| `tensor_neg`, `tensor_abs`, `tensor_square`, `tensor_sign` | même dtype | même dtype |
| `tensor_log`, `tensor_exp`, `tensor_sqrt` | `float32` | même dtype |

## Valeurs limites

| Cas | Résultat |
| --- | --- |
| Addition, soustraction, multiplication entières qui débordent | Retour à zéro (modulo 2^64 puis tronqué au dtype), sans erreur |
| `uint8` : `0 - 1` | `255` |
| `bool + bool` | Vrai si l'un des deux est vrai |
| Division ou modulo **entier** par zéro | Erreur : `tensor_div: integer division by zero`, résultat `NULL` |
| Division ou modulo **flottant** par zéro | `inf`, `-inf` ou `NaN`, sans erreur |
| `INT64_MIN / -1` | `INT64_MIN` |
| Division entière | Tronque vers zéro (`-7 / 2` donne `-3`) |
| Modulo | Reste de même signe que `a` (`-7 % 3` donne `-1`) |
| `tensor_pow` entier, exposant négatif | `0`, sauf pour une base de `1` ou de `-1` |
| `log(0)` | `-inf` |
| `log` ou `sqrt` d'un nombre négatif | `NaN` |
| `tensor_maximum` ou `tensor_minimum` avec un `NaN` | `NaN` (il l'emporte) |
| `tensor_sign` de `NaN`, de `0` | `NaN`, `0` |
| `abs(INT64_MIN)` | `INT64_MIN` |
| `tensor_neg` sur un `bool` | Aucun changement |

## Comparaisons

Les six comparaisons retournent un tenseur `DT_BOOL` de même shape que les
opérandes : `1` si la comparaison est vraie, `0` sinon.

```c
tensor_t *mask = tensor_greater(x, y);  /* x > y, élément par élément */
```

- `a` et `b` doivent avoir la même shape ; leurs dtypes peuvent différer.
- Chaque valeur est lue avec son dtype puis convertie vers le dtype promu.
  Entre entiers la comparaison est exacte ; avec un flottant, un grand `int64`
  est arrondi.
- Avec un `NaN`, toutes les comparaisons sont fausses sauf `tensor_not_equal`.

## Opérations personnalisées

Pour une opération qui n'existe pas, fournissez deux fonctions : une pour les
éléments entiers, une pour les éléments flottants.

```c
typedef struct binary_fns {
    int64_t (*i)(int64_t x, int64_t y);  /* bool, uint8, int32, int64 */
    double  (*f)(double x, double y);    /* float32, float64 */
} binary_fns_t;
```

- Le résultat suit le dtype promu de `a` et `b` : si ce dtype est entier,
  la fonction `i` décide, sinon la fonction `f`.
- `i` reçoit les valeurs en `int64_t`, `f` en `double`. Le résultat est
  reconverti dans le dtype du résultat.
- `fns`, `fns->i` et `fns->f` ne doivent pas être `NULL`.
- `tensor_custom_unary_op` fonctionne de la même façon avec `unary_fns_t`
  (fonctions à un argument) et garde le dtype de l'entrée.

## Erreurs

Une opération qui échoue retourne `NULL` et écrit un message qui cite la
fonction appelée :

| Message | Cause |
| --- | --- |
| `tensor_sub: a or b is not valid` | Un opérande est `NULL` ou incohérent |
| `tensor_mul: shape mismatch (ndim 1 and 2, or different sizes)` | Les shapes diffèrent |
| `tensor_div: integer division by zero` | Diviseur entier nul |
| `tensor_less: shape mismatch (ndim 1 and 1, or different sizes)` | Comparaison de shapes différentes |
| `tensor_log: tensor is NULL` | Opérande unaire invalide |
| `tensor_custom_binary_op: fns->i and fns->f must not be NULL` | Fonction manquante |
| `tensor_new: cannot allocate N bytes` | Mémoire insuffisante pour le résultat |

Voir aussi [Gestion des erreurs](erreurs.md).
