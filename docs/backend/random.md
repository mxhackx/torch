---
title: Module random de libtorch : générateur xoshiro256** et algorithmes de tirage
description: Conception du module random de libtorch en C : xoshiro256** initialisé par SplitMix64, état par thread, Box-Muller, tirages sans biais, binomiale, Poisson et choix pondéré.
---
# Module random

## Rôle

`random` produit des tenseurs de tirages aléatoires. Il dépend de `tensor` et
`error`. Les lois théoriques (densités, fonctions de répartition) relèvent de
`proba`.

## Générateur

Le générateur est **xoshiro256\*\***, d'état 4 mots de 64 bits (`seed.c`).

- **Initialisation** : `random_seed` remplit l'état avec quatre appels à
  **SplitMix64**. Une graine seule donne ainsi un état bien mélangé, jamais
  entièrement nul (un état nul bloquerait xoshiro), et deux graines voisines
  donnent des suites sans rapport.
- **Un état par thread** : `static _Thread_local uint64_t state[4]`. Aucun
  verrou, et la suite d'un thread ne dépend que de sa graine.
- **Graine par défaut** : tant que `random_seed` n'a pas été appelée, l'état
  est rempli avec `0x5EED` au premier tirage. Les programmes et les tests sont
  reproductibles.

Trois fonctions internes (sans `API`, déclarées dans `random/include/proto.h`)
servent à tous les tirages :

| Fonction | Rôle |
| --- | --- |
| `random_next_u64` | Entier brut de 64 bits |
| `random_next_double` | Réel sur [0, 1[ avec 53 bits |
| `random_below(range)` | Entier sur [0, range[ **sans biais** : rejette la zone incomplète au lieu d'utiliser un modulo |

## Algorithmes

| Fonction | Méthode |
| --- | --- |
| `random_rand` | 24 bits pour `float32`, 53 pour `float64` : avec 53 bits, l'arrondi en `float32` pourrait donner exactement 1 |
| `random_randn` | Box-Muller par paires ; pour une taille impaire, la dernière valeur de la paire est jetée |
| `random_normal` | `randn`, puis `mean + std × z` |
| `random_uniform` | `low + (high − low) × u` |
| `random_cauchy` | `x0 + gamma × tan(π (u − 0,5))` |
| `random_randint` | `low + (tirage mod plage)`, la plage étant calculée en non signé pour éviter un débordement |
| `random_bernoulli` | tirage uniforme inférieur à `p` |
| `random_binomial` | Sauts géométriques de succès en succès : coût en `n × min(p, 1 − p)`. Par symétrie, `p > 0,5` donne `n − binomial(n, 1 − p)` |
| `random_poisson` | Knuth par tranches de 30 (somme de lois de Poisson) : coût en O(lambda), d'où la borne à 1e7 |
| `random_choice` | Fisher-Yates partiel sans remise ; sommes cumulées et recherche binaire avec remise et poids ; retraits successifs sans remise avec poids |
| `random_permutation` | Fisher-Yates |
| `random_shuffle` | Fisher-Yates sur les tranches, en place ; les positions viennent des strides, donc une vue non contiguë convient |

## Choix de conception

- Les résultats entiers (`randint`, `bernoulli`, `binomial`, `poisson`,
  `permutation`) sont en `int64`, faute de paramètre `dtype`.
- Les poids de `random_choice` sont normalisés et jamais modifiés : le module
  travaille sur une copie.

## Fichiers

| Fichier | Contenu |
| --- | --- |
| `seed.c` | état, `random_seed`, `random_next_u64`, `random_next_double`, `random_below` |
| `rand.c` | `random_rand`, `random_randn`, `random_randint` |
| `continuous.c` | `random_uniform`, `random_normal`, `random_cauchy` |
| `discrete.c` | `random_bernoulli`, `random_binomial`, `random_poisson` |
| `choice.c` | `random_choice` |
| `permutation.c` | `random_permutation` |
| `shuffle.c` | `random_shuffle` |
