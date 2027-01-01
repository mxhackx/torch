---
title: Fonctions de perte avec libtorch : valeur et gradient en C
description: Calculer en C des pertes de régression, de classification binaire, multiclasse, de distributions et de vecteurs avec libtorch, chacune avec son gradient et trois modes de réduction.
---
# Fonctions de perte

Le module `loss` calcule des fonctions de perte et leurs gradients. Chaque perte
existe en **deux fonctions sœurs** :

- `loss_xxx(pred, target, [paramètres], reduction)` retourne la valeur ;
- `loss_xxx_grad(...)` retourne la dérivée de cette valeur **déjà réduite** par
  rapport à `pred`, dans un tenseur de la forme de `pred`.

Chaque résultat est un **nouveau tenseur** à libérer avec `tensor_release`. En
cas d'échec, la fonction retourne `NULL` et `last_error()` donne la cause.

## Réduction

| `reduction_t` | Valeur | Gradient |
| --- | --- | --- |
| `REDUCTION_NONE` | un terme par élément (ou par ligne) | dérivée de la somme des termes |
| `REDUCTION_SUM` | la somme des termes | dérivée de la somme des termes |
| `REDUCTION_MEAN` | la moyenne des termes | dérivée de la moyenne (le facteur 1/N est inclus) |

## Types

Le résultat est en `float32` si `pred` est en `float32`, sinon en `float64`.
Les calculs sont faits en `float64`. Les tenseurs non contigus sont acceptés.

## Pertes de régression

| Perte | Terme | Paramètre |
| --- | --- | --- |
| `loss_mse` | (p − t)² | |
| `loss_mae` | \|p − t\| | |
| `loss_huber` | quadratique puis linéaire | `delta > 0` |
| `loss_smooth_l1` | comme Huber, normalisée | `beta ≥ 0` |
| `loss_log_cosh` | log(cosh(t − p)) | |
| `loss_poisson` | p − t log p | `pred > 0` |
| `loss_mape` | 100 \|(t − p) / t\| | `target ≠ 0` |
| `loss_mspe` | ((t − p) / t)² | `target ≠ 0` |
| `loss_msle` | (log(1 + t) − log(1 + p))² | valeurs > −1 |
| `loss_pinball` | perte quantile | `q` dans [0, 1] |
| `loss_weighted_mse` | w (p − t)² | tenseur de poids ≥ 0 |
| `loss_rmse` | racine de la moyenne des carrés | pas de réduction |

```c
uint64_t n = 3;
double p[3] = {1.0, 2.0, 3.0}, t[3] = {1.0, 2.0, 5.0};
tensor_t *pred = tensor_from_data(p, sizeof(p), 1, &n, DT_FLOAT64);
tensor_t *target = tensor_from_data(t, sizeof(t), 1, &n, DT_FLOAT64);
tensor_t *loss = loss_mse(pred, target, REDUCTION_MEAN);   /* 4/3 */
tensor_t *grad = loss_mse_grad(pred, target, REDUCTION_MEAN);
```

## Classification binaire

| Perte | Entrées |
| --- | --- |
| `loss_bce` | probabilités dans [0, 1], cibles dans [0, 1] (log borné à 1e-12) |
| `loss_bce_with_logits` | scores réels, cibles dans [0, 1] (stable pour les grands scores) |
| `loss_hinge`, `loss_squared_hinge` | scores, cibles dans [−1, 1] |
| `loss_exponential` | scores, cibles dans [−1, 1] |
| `loss_focal(alpha, gamma)` | probabilités, cibles 0 ou 1 |

## Distributions et classes

`loss_kl_div` et `loss_cce` comparent des distributions : la **dernière
dimension** est celle des classes, chaque ligne donne un terme, puis la réduction
agit sur les lignes. Un tenseur de rang 1 est un seul échantillon.

`loss_cross_entropy` (scores), `loss_nll` (log-probabilités), `loss_sparse_cce`
et `loss_brier` (probabilités) prennent des **étiquettes entières** : un tenseur
d'entiers de la forme de `pred` sans sa dernière dimension. Une classe hors de
`[0, classes[` est refusée.

## Pertes sur des vecteurs

`loss_dice(epsilon)`, `loss_wasserstein`, `loss_contrastive(label, margin)`,
`loss_cosine_embedding(label, margin)` et `loss_triplet(anchor, positive,
negative, margin)` traitent tout le tenseur comme **un seul vecteur** et
retournent un scalaire (rang 0). Leurs gradients ont la forme de `pred`, sauf
celui de `loss_triplet_grad` de forme `(3, n)` : une ligne par entrée (ancre,
positif, négatif).

## Erreurs

Les messages suivent `fonction: cause`, par exemple
`loss_huber: delta must be positive and finite, got 0`. Causes fréquentes :
formes différentes, tenseur vide, réduction inconnue, valeur hors du domaine,
étiquette hors bornes.
