---
title: Architecture de libbackend : modules et choix C
description: Découpage de libbackend en modules error, storage et tensor, visibilité des symboles, organisation des headers et système de build.
---
# Architecture

## Modules

| Module | Rôle | Dépend de |
| --- | --- | --- |
| [error](error.md) | Dernier message d'erreur | rien |
| [storage](storage.md) | Zone mémoire partagée et compteur de références | error |
| [tensor](tensor.md) | Interprétation de la mémoire : forme, strides, type | storage, error |

Les [types d'éléments](dtype.md) font partie du module tensor.

Un tenseur ne possède pas directement ses octets : il pointe vers un storage.
Plusieurs tenseurs peuvent ainsi partager les mêmes données sans les copier.

## Fichiers

Un fichier `.c` contient au plus 5 fonctions non statiques et 5 statiques. Les
fonctions de plus de 60 lignes et les fonctions primordiales (`new`, `get`,
`set`) ont leur propre fichier.

| Module | Fichier | Contenu |
| --- | --- | --- |
| error | `error.c` | message d'erreur |
| storage | `new.c` | création |
| storage | `storage.c` | références, libération, redimensionnement |
| storage | `data.c` | accès, remplissage, échange |
| storage | `info.c` | taille, compteur, état |
| storage | `copy.c` | copies et clone |
| storage | `write.c` | écriture d'un élément, remplissage par motif |
| tensor | `new.c` | création |
| tensor | `tensor.c` | libération |
| tensor | `shape_args.c` | vérification de ndim, shape et dtype |
| tensor | `view.c` | création d'une vue |
| tensor | `layout.c` | vérification du layout |
| tensor | `valid.c` | validité d'un tenseur |
| tensor | `info.c` | nombre d'éléments, forme, vide |
| tensor | `get.c` | lecture d'un élément |
| tensor | `set.c` | écriture d'un élément |
| tensor | `accessors.c` | données, dimensions, strides, tailles |
| tensor | `props.c` | dtype, contiguïté, offset, lecture seule |
| tensor | `create.c` | tenseurs vides, de zéros, de uns, d'une valeur |
| tensor | `from_data.c` | tenseur à partir de données |
| tensor | `fill.c` | remplissage |
| tensor | `dtype.c` | tailles, noms, promotion |
| tensor | `dtype_kind.c` | familles de types |

## Visibilité des symboles

La bibliothèque est compilée avec `-fvisibility=hidden`. Seules les fonctions
marquées `API` sont exportées. Les fonctions `storage_*`, `dtype_*` et
`set_error` restent internes, ce qui permet de les changer librement.

## Headers

Chaque module a son dossier `include/` avec `main.h`, `proto.h` et au besoin
`struct.h`. Le Makefile place le dossier du module en premier dans le chemin de
recherche. `api/include/` regroupe l'ensemble pour les tests et les
utilisateurs.

## Build et tests

- `make` : `libbackend.so`, optimisée (`-O2`).
- `make tests_run` : tests Criterion avec AddressSanitizer et UBSan.
- `make coverage` : couverture avec gcovr.

Les tests sont liés aux objets, pas à la bibliothèque : ils peuvent donc
appeler les fonctions internes.
