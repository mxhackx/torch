---
title: Module error de libbackend : erreurs par thread
description: Conception du module error de libbackend : tampon local à chaque thread, format des messages et règles d'écriture avec set_error.
---
# Module error

## Choix

Les fonctions C signalent l'échec par leur retour, qui ne dit pas pourquoi. Le
module garde donc un message lisible, sur le modèle de `errno`.

- Un tampon de 256 octets par thread (`_Thread_local`) : aucun verrou.
- Aucune allocation : signaler un manque de mémoire reste possible.
- `set_error` suit le format de `printf`, vérifié à la compilation.

## Règles d'écriture

- Format `fonction: cause`, avec les valeurs utiles.
- Écrire le message au point d'échec. Ne pas l'écraser plus haut si le message
  d'origine est plus précis.
- Les questions (`dtype_is_*`, `storage_is_*`) ne sont pas des erreurs.
- Libérer `NULL` n'est pas une erreur, comme `free(NULL)`.

## Limite

Un succès n'efface pas le message : il faut lire `last_error` seulement après
un échec.
