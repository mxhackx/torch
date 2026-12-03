---
title: Démarrage rapide avec libbackend (tenseurs en C)
description: Compiler libbackend, créer un tenseur en C, lire sa forme et ses éléments, et gérer les erreurs : un premier programme complet.
---
# Démarrage rapide

## Compiler la bibliothèque

```sh
cd api
make
```

La commande produit `api/libbackend.so`.

## Premier programme

```c
#include <inttypes.h>
#include "main.h"

int main(void)
{
    const uint64_t shape[2] = {2, 3};
    const int64_t indices[2] = {-1, -1};
    tensor_t *t = tensor_new(2, shape, 2, DT_INT32);
    int32_t value = 0;

    if (!t){
        fprintf(stderr, "%s\n", last_error());
        return 1;
    }
    printf("elements: %zu\n", tensor_numel(t));
    printf("shape: %" PRIu64 "x%" PRIu64 "\n",
        tensor_shape(t)[0], tensor_shape(t)[1]);
    if (!tensor_get(t, indices, 2, &value))
        fprintf(stderr, "%s\n", last_error());
    tensor_release(t);
    return 0;
}
```

## Compiler et lancer le programme

Depuis la racine du projet, avec le programme dans `demo.c` :

```sh
gcc -std=c11 demo.c -Iapi/include -Lapi -lbackend -o demo
LD_LIBRARY_PATH=api ./demo
```

Sortie :

```
elements: 6
shape: 2x3
```

## Et ensuite

- Calculer avec des tenseurs : [Opérations sur les tenseurs](operations.md).
- Toutes les fonctions : [Référence de l'API](reference.md).

## À savoir avant de commencer

- **Les données d'un nouveau tenseur ne sont pas initialisées** : écrivez avant
  de lire. Dans l'exemple, la valeur lue par `tensor_get` est indéterminée.
- Pour écrire dans un tenseur, utilisez `tensor_set`.
- Tout tenseur créé doit être libéré avec `tensor_release`.
- `include/main.h` déclare aussi des fonctions internes ou pas encore écrites.
  Seules celles de la [référence](reference.md) sont utilisables.
