---
title: Module activation de libtorch : moteurs élément par élément et par ligne
description: Conception du module activation de libtorch en C : termes valeur et dérivée, moteur élément par élément, moteur par ligne pour softmax, produit jacobienne-vecteur et stabilité numérique.
---
# Module activation

## Rôle

`activation` calcule des activations et leurs dérivées. Il dépend de `tensor` et
`error` seulement, pas de `autograd` : c'est `autograd` qui appellera ces
fonctions dans un nœud dédié, et multipliera la dérivée par le gradient amont.

## Deux familles, deux moteurs

| Moteur | Fichier | Fonction | Activations |
| --- | --- | --- | --- |
| `activation_elementwise` | `elementwise.c` | un terme `activation_term_fn` par élément | identity, relu, sigmoid, tanh, gelu, leaky_relu, elu |
| `activation_rowwise` | `rows.c` | une fonction `activation_row_fn` par ligne | softmax, log_softmax |

Un terme reçoit `x` et ses paramètres et écrit la valeur **et** la dérivée :
les deux fonctions jumelles d'une activation appellent le même terme, ce qui
garde valeur et dérivée cohérentes. Les fichiers sont découpés par thème
(`linear.c`, `smooth.c`, `gelu.c`, `leaky.c`, `softmax.c`, `log_softmax.c`).

## Liste des activations

`include/activation_op_list.def` (X-macro `ACTIVATION_OP(genre, nom, ID)`) liste les
9 activations et leur signature (`0`, `1`, `ROWS`). `autograd` la lit pour créer
ses nœuds d'activation, et `proto.h` en génère les 18 prototypes (`activation_<nom>`
et `activation_<nom>_grad`).

## Produit jacobienne-vecteur

La dérivée de softmax est une jacobienne n × n par ligne. La construire coûte
O(n²) mémoire par ligne. Le module calcule donc directement le produit avec le
gradient amont `u` :

- softmax : `s (u − Σ u s)` ;
- log-softmax : `u − softmax · Σ u`.

Le coût est linéaire par ligne et c'est exactement ce que demande la
rétropropagation.

## Calcul en float64 et stabilité

Les entrées sont converties en `float64` contigu par `tensor_cast` (tous les
dtypes, vues non contiguës comprises), et le résultat est rendu en `float32` si
l'entrée l'est.

- Sigmoïde : deux branches selon le signe de `x`, sans dépassement.
- Tanh : `tanh` de la libm. ELU : `expm1` pour la précision près de 0.
- Softmax et log-softmax : soustraction du maximum de la ligne
  (`activation_sum_exp`). Les entrées non finies sont refusées.
- Dérivées en 0 : ReLU vaut 0, Leaky ReLU et ELU valent 1.

## Vérification

Les tests comparent valeurs et dérivées à des références, les dérivées et les
produits jacobienne-vecteur à des différences finies, et couvrent les erreurs,
les dtypes, les rangs et les vues transposées.
