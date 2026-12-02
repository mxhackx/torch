---
title: Module storage : mémoire et compteur de références
description: Conception du module storage de libbackend : structure opaque, comptage de références, redimensionnement, copies et cas limites.
---
# Module storage

## Rôle

Un storage est une zone d'octets, sans notion de type ni de forme.

## Choix

**Structure opaque.** Le header déclare seulement `typedef struct storage
storage_t;`. La définition est dans `include/struct.h`, inclus seulement par
les fichiers du module : les autres modules passent par les fonctions.

**Compteur de références.** `storage_new` démarre à 1, `storage_retain`
incrémente, `storage_release` décrémente et libère à 0. Les vues pourront ainsi
partager les données.

**Aucune initialisation.** `storage_new` ne met pas la mémoire à zéro. C'est à
l'appelant d'utiliser `storage_zero` ou `storage_fill`.

**Taille 0.** Le storage existe mais `data` vaut `NULL`.

## Fonctions

| Fonction | Rôle |
| --- | --- |
| `storage_new`, `storage_clone` | Créer, copier |
| `storage_retain`, `storage_release` | Partager, rendre |
| `storage_zero`, `storage_fill` | Initialiser |
| `storage_set`, `storage_fill_value` | Écrire un élément, remplir avec un motif à partir d'un offset |
| `storage_copy_from`, `storage_copy_to`, `storage_copy` | Transférer des octets |
| `storage_swap` | Échanger données et tailles, pas les compteurs |
| `storage_resize` | Redimensionner, seulement si non partagé |
| `storage_data`, `storage_const_data` | Accéder aux octets |

## Cas limites à connaître

- `storage_free` libère sans regarder le compteur : préférer
  `storage_release`.
- `storage_retain` s'arrête à `SIZE_MAX`, mais `storage_release` décrémente
  quand même un compteur saturé.
