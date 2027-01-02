---
title: libfrost, une bibliothèque de tenseurs en C
description: Documentation de libfrost, bibliothèque de tenseurs écrite en C11 : guide de l'API pour les développeurs et conception interne.
---
# libfrost : des tenseurs en C

libfrost est une bibliothèque de tenseurs multidimensionnels écrite en C11.
Elle gère jusqu'à 8 dimensions et 6 types d'éléments.

## Utiliser la bibliothèque

- [Démarrage rapide](api/index.md) : compiler et écrire un premier programme.
- [Opérations sur les tenseurs](api/operations.md) : calcul, dtypes et fonctions personnalisées.
- [Algèbre linéaire](api/linalg.md) : matrice identité et diagonale.
- [Nombres aléatoires](api/random.md) : graine, lois de tirage, choix et permutation.
- [Fonctions d'activation](api/activation.md) : valeur, dérivée et produit jacobienne-vecteur.
- [Probabilités](api/proba.md) : événements, combinatoire, lois et ajustements.
- [Fonctions de perte](api/loss.md) : pertes et gradients, réductions et erreurs.
- [Tables de données](api/cuddle.md) : lire un CSV, filtrer, trier, grouper et passer aux tenseurs.
- [Référence des fonctions](api/reference.md) : signatures et comportements.
- [Gestion des erreurs](api/erreurs.md) : lire et comprendre les messages.

## Comprendre la conception

- [Architecture](backend/architecture.md) : modules et règles communes.
- [Module tensor](backend/tensor.md) : forme, strides et vues.
- [Opérations élément par élément](backend/operations.md) : X-macros et moteurs.
- [Module linalg](backend/linalg.md) : matrices, batch et diagonale.
- [Module random](backend/random.md) : xoshiro256**, état par thread et algorithmes de tirage.
- [Module autograd](backend/autograd.md) : graphe de calcul, nœud à parents flexibles, références et mode sans gradient.
- [Module activation](backend/activation.md) : moteurs élément par élément et par ligne.
- [Module proba](backend/proba.md) : comptage, fonctions incomplètes et quantiles.
- [Module loss](backend/loss.md) : paires valeur et gradient, moteurs par élément, par ligne et par étiquette.
- [Module cuddle](backend/cuddle.md) : colonnes portées par des tenseurs, types générés, tri stable.
- [Module storage](backend/storage.md) : mémoire et compteur de références.
- [Types d'éléments](backend/dtype.md) : dtypes et promotion.
- [Module error](backend/error.md) : messages d'erreur par thread.

## Vision

- [Langage tensoriel](langage.md) : le langage envisagé pour le frontend, dont libfrost serait le runtime.

## État du projet

Le projet est en développement. Il permet de créer un tenseur, de le décrire,
de lire et d'écrire ses éléments, de le copier, et de calculer élément par
élément (`add`, `sub`, `mul`, `div`, `mod`, `pow`, `neg`, `abs`, `log`, `exp`,
`sqrt`, plus vos propres opérations), de comparer, de changer de forme, de
diffuser, de réduire (`sum`, `mean`…) et de multiplier des matrices. Il reste
le changement de device (`tensor_to`).
