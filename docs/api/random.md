---
title: Nombres aléatoires avec libtorch : tirages de tenseurs reproductibles
description: Tirer des tenseurs aléatoires en C avec libtorch : loi uniforme, normale, Bernoulli, binomiale, Poisson, Cauchy, choix d'éléments et permutation, avec une graine par thread.
---
# Nombres aléatoires

Le module `random` crée des tenseurs remplis de tirages aléatoires. Chaque
résultat est un **nouveau tenseur contigu** à libérer avec `tensor_release`. En
cas d'échec, la fonction retourne `NULL` et `last_error()` donne la cause.

## Graine et reproductibilité

```c
random_seed(42);
tensor_t *a = random_rand(2, (uint64_t[]){3, 4}, DT_FLOAT64);
random_seed(42);
tensor_t *b = random_rand(2, (uint64_t[]){3, 4}, DT_FLOAT64);
/* a et b sont identiques */
```

- Le générateur est **par thread** : `random_seed` ne règle que le thread qui
  l'appelle. Un nouveau thread repart de la graine par défaut (`0x5EED`) :
  donnez-lui une graine différente.
- Sans appel à `random_seed`, la suite est la même à chaque exécution.

## Fonctions

| Fonction | Résultat |
| --- | --- |
| `random_rand(ndim, shape, dtype)` | Réels uniformes sur [0, 1[ (`float32` ou `float64`) |
| `random_randn(ndim, shape, dtype)` | Loi normale de moyenne 0 et d'écart-type 1 |
| `random_uniform(ndim, shape, dtype, low, high)` | Réels uniformes sur [low, high[ |
| `random_normal(ndim, shape, dtype, mean, std)` | Loi normale de paramètres donnés |
| `random_cauchy(ndim, shape, dtype, x0, gamma)` | Loi de Cauchy |
| `random_randint(ndim, shape, low, high)` | Entiers `int64` sur [low, high[ |
| `random_bernoulli(ndim, shape, p)` | 0 ou 1 (`int64`), 1 avec la probabilité `p` |
| `random_binomial(ndim, shape, n, p)` | Nombre de succès sur `n` essais (`int64`) |
| `random_poisson(ndim, shape, lambda)` | Loi de Poisson de moyenne `lambda` (`int64`, `lambda` au plus 1e7) |
| `random_choice(t, count, replace, probs)` | `count` éléments d'un tenseur à une dimension |
| `random_permutation(n)` | Permutation de 0 à n − 1 (`int64`) |
| `random_shuffle(t, axis)` | Mélange **en place** les tranches de `t` le long de `axis` (`true` si réussi) |

Les fonctions à `dtype` refusent un type non flottant : un tirage dans [0, 1[
converti en entier ne donnerait que des zéros.

## random_choice

```c
tensor_t *picked = random_choice(values, 5, false, NULL);
```

- `values` est un tenseur à une dimension non vide ; le résultat a le même dtype.
- `replace` à `false` : les éléments sont distincts et `count` ne dépasse pas la
  taille de `values`.
- `probs` : tenseur flottant à une dimension de même taille, ou `NULL` pour des
  éléments également probables. Les poids sont normalisés (pas besoin de sommer à 1).
  Sans remise, il faut au moins `count` poids non nuls.

## random_shuffle

```c
random_shuffle(matrix, 0);   /* les lignes changent d'ordre, chacune reste entière */
```

Seul l'ordre des tranches change, comme `numpy.random.shuffle`. Une vue partage
le storage de son tenseur : la mélanger modifie aussi l'original.

## Erreurs

| Cause | Message |
| --- | --- |
| dtype non flottant | `random_rand: dtype int32 is not a float type` |
| bornes incorrectes | `random_randint: low (5) must be less than high (5)` |
| probabilité hors de [0, 1] | `random_bernoulli: p (1.5) must be between 0 and 1` |
| axe hors limites | `random_shuffle: axis 2 is out of range for a tensor of 2 dimensions` |
| trop d'éléments sans remise | `random_choice: cannot take 4 elements without replacement from 3` |
