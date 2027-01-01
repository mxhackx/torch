---
title: Module loss de libfrost : moteurs de pertes et gradients analytiques
description: Conception du module loss de libfrost en C : paires valeur et gradient, moteurs élément par élément, par ligne et par étiquette, calcul en float64, validation et découpage des fichiers.
---
# Module loss

## Rôle

`loss` calcule des pertes et leurs gradients analytiques. Il dépend de `tensor`
et `error` seulement. Il ne dépend **pas** de `autograd` : c'est `autograd` qui
pourra appeler `loss_xxx_grad` dans la règle de rétropropagation d'un nœud de
perte.

## Contrat

- Deux fonctions sœurs par perte, `loss_xxx` et `loss_xxx_grad`, avec les mêmes
  arguments `(pred, target, [paramètres], reduction)`.
- Le gradient est celui de la valeur **réduite** : il inclut 1/N pour `MEAN`.
- Le gradient a la forme de `pred` (sauf `loss_triplet_grad`, de forme `(3, n)`).
- `NULL` et `set_error` pour toute entrée invalide.

## Un terme, un moteur

Chaque perte élémentaire est une fonction `static` de type `loss_term_fn` :
elle reçoit une prédiction, une cible et des paramètres, valide le couple, puis
écrit la valeur et la dérivée du terme. Les fichiers générés par thème
(`regression.c`, `robust.c`, `binary.c`, ...) ne contiennent que ces termes et
les deux fonctions publiques qui appellent un moteur.

| Moteur | Fichier | Rôle |
| --- | --- | --- |
| `loss_elementwise` | `elementwise.c` | un terme par élément, puis réduction |
| `loss_rowwise` | `rows.c` | somme des termes d'une ligne, puis réduction des lignes |
| `loss_indexed` | `indexed.c` | une fonction par ligne (`loss_row_fn`) et une étiquette entière par ligne |

Les fonctions communes (`common.c`) valident la paire (`loss_check_pair`), la
réduction (`loss_check_reduction`), réduisent (`loss_fold`), calculent le facteur
du gradient (`loss_scale`) et construisent le résultat (`loss_make`).

## Liste des pertes

`include/loss_op_list.def` (X-macro `LOSS_OP(genre, nom, ID)`) liste les 29 pertes
et leur signature (`L0`, `L1`, `P0`, `TRI`...). `autograd` la lit pour créer ses
nœuds de perte, et `proto.h` en génère les 58 prototypes (`loss_<nom>` et
`loss_<nom>_grad`).

## Calcul en float64

Les entrées sont converties en `float64` contigu par `tensor_cast` : cela gère
tous les dtypes et les vues non contiguës avec un seul chemin de code. Le
résultat est rendu en `float32` si `pred` l'est.

## Stabilité

- Logarithmes bornés à `1e-12` (`bce`, `focal`, `sparse_cce`).
- `bce_with_logits` utilise `max(x, 0) − x t + log1p(exp(−|x|))`.
- `cross_entropy` soustrait le maximum de la ligne avant l'exponentielle.
- `rmse` a un gradient nul quand la perte est nulle.

## Vérification

Les tests comparent chaque valeur à une référence calculée à la main et chaque
gradient à une différence finie centrée `(f(x+h) − f(x−h)) / 2h`, pour les trois
réductions. Ils couvrent aussi les erreurs, `float32` et les étiquettes entières.

## Limites

Non implémentés : la fonction résiduelle `loss` de la référence Python, la
moyenne pondérée de `weighted_mse`, la vérification que les lignes de `kl_div`
et `cce` somment à 1, et le nœud `autograd` qui appellera ces gradients.
