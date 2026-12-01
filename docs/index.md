---
title: libbackend, une bibliothèque de tenseurs en C
description: Documentation de libbackend, bibliothèque de tenseurs écrite en C11 : guide de l'API pour les développeurs et conception interne.
---
# libbackend : des tenseurs en C

libbackend est une bibliothèque de tenseurs multidimensionnels écrite en C11.
Elle gère jusqu'à 8 dimensions et 6 types d'éléments.

## Utiliser la bibliothèque

- [Démarrage rapide](api/index.md) : compiler et écrire un premier programme.
- [Référence des fonctions](api/reference.md) : signatures et comportements.
- [Gestion des erreurs](api/erreurs.md) : lire et comprendre les messages.

## Comprendre la conception

- [Architecture](backend/architecture.md) : modules et règles communes.
- [Module tensor](backend/tensor.md) : forme, strides et vues.
- [Module storage](backend/storage.md) : mémoire et compteur de références.
- [Types d'éléments](backend/dtype.md) : dtypes et promotion.
- [Module error](backend/error.md) : messages d'erreur par thread.

## État du projet

Le projet est en développement. Il permet de créer un tenseur, de le décrire
et de lire ses éléments. Il n'y a pas encore de fonction publique pour écrire
des données, ni d'opérations de calcul.
