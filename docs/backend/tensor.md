---
title: Module tensor : forme, strides et offset en C
description: Représentation d'un tenseur dans libtorch : shape, strides, offset, calcul de la position d'un élément et contrôles de débordement.
---
# Module tensor

## Représentation

```c
typedef struct tensor {
    storage_t *storage;
    uint64_t shape[MAX_NDIM];
    uint64_t strides[MAX_NDIM];
    uint8_t ndim;
    uint64_t offset;
    dtype_t dtype;
} tensor_t;
```

La position d'un élément, **en éléments**, vaut :

```
offset + somme(indice[i] * strides[i])
```

Multipliée par la taille du dtype, elle donne l'octet dans le storage.

## Ordre des dimensions

`shape`, `strides` et les indices suivent l'ordre **(z, y, x)**. La dernière
dimension, x, varie le plus vite : son stride vaut 1. Pour une forme
`{z, y, x}`, les strides sont `{y * x, x, 1}` et la position d'un élément est
`z_i * y * x + y_i * x + x_i`.

## Choix

- **Tableaux de taille fixe** (8 dimensions) : une seule allocation pour la
  structure.
- **Ordre ligne** : la dernière dimension a un stride de 1. Une forme `2x3x4`
  donne les strides `12, 4, 1`.
- **Dimension 0** : elle compte comme 1 dans le calcul des strides.
- **Strides en éléments**, indépendants du dtype.
- **Stride 0** : une dimension répétée sans copie.

## Validité

`tensor_is_valid(caller, tensor)` (`is_valid.c`, `check_layout.c`) calcule le
plus grand index accessible et vérifie qu'il tient dans le storage. Les
multiplications et additions sont contrôlées contre le débordement. Un tenseur
vide (une dimension à 0) est valide si son storage ne contient aucun octet ; il
n'a alors pas d'index maximal et les contrôles de strides sont sautés. `caller`
est le nom de la fonction appelante : il préfixe le message d'erreur.

Les fonctions qui reçoivent un tenseur de l'extérieur l'appellent, mais pas les
boucles internes : un tenseur validé une fois n'est pas revalidé à chaque
élément.

## Accès à un élément

`tensor_position` (`position.c`) transforme des indices en position en octets :
elle valide le tenseur, refuse un tenseur vide, vérifie le nombre d'indices,
accepte les indices négatifs (comptés depuis la fin) puis appelle
`tensor_byte_offset`. `tensor_get` et `tensor_set` ne font que valider leur
pointeur de valeur, appeler `tensor_position` puis copier (`memcpy` pour `get`,
`memmove` pour `set`, car la valeur peut se trouver dans le tenseur lui-même).

## Vues

`tensor_view` (`view.c`) crée un tenseur qui partage le storage de la source.
Son `offset` est **relatif** à celui de la source : la vue commence à
`source->offset + offset`, ce qui permet de créer une vue d'une vue. Le
compteur de références monte de 1, et `tensor_release` le rend. La vue doit
tenir dans le storage : l'étendue (dernier index accessible + 1), multipliée
par la taille d'un élément puis ajoutée à l'offset total, est comparée à la taille du
storage, avec contrôle des débordements. `shape_args.c` partage la validation de
`ndim`, `shape` et `dtype` avec `tensor_new`.

## Création et remplissage

`create.c` regroupe `tensor_empty`, `tensor_zeros`, `tensor_ones` et
`tensor_full`, qui passent tous par `tensor_new` puis remplissent le storage
avec `storage_zero` ou `storage_fill_value`. Pour `tensor_ones`, la valeur 1 est
écrite au format du dtype. `tensor_from_data` copie des données et exige une
taille exacte. `tensor_fill` parcourt les éléments avec les strides et
l'offset : il fonctionne donc sur une vue sans toucher au reste du storage.

## Opérations élément par élément

Les opérations binaires (`add`, `sub`, `mul`, `div`, `mod`, `pow`), unaires
(`neg`, `abs`, `log`, `exp`, `sqrt`) et personnalisées sont décrites par des
listes X-macro et exécutées par deux moteurs, `tensor_elementwise` et
`tensor_unary`. Voir [Opérations élément par élément](operations.md).

## Changements de forme

Les fonctions de forme calculent une nouvelle `shape`, de nouveaux `strides` et
un `offset`, puis appellent `tensor_view`, qui vérifie que tout tient dans le
storage. Deux exceptions :

- `tensor_reshape` d'un tenseur non contigu copie d'abord les éléments
  (PyTorch sait parfois créer une vue dans ce cas, pas libtorch) ;
- un résultat vide a son propre storage, car `check_tensor_layout` refuse un
  tenseur vide posé sur un storage non vide.

## Réductions, diffusion et produits

- `tensor_reduce` (`reduce.c`) sert les six réductions : il parcourt les
  éléments du résultat, puis la ligne réduite avec le stride de l'axe. Il est
  piloté par `tensor_reduce_t`, un enum ordinaire.
- La diffusion ne crée que des vues, avec un stride nul sur les dimensions
  répétées.
- `matmul` et `dot` partagent un moteur naïf à trois boucles, sans découpage par
  blocs : correct, mais lent sur de grandes matrices.

## Limites actuelles

- `tensor_new` accepte une dimension supérieure à `INT64_MAX` dans un tenseur
  vide, que `tensor_is_valid` refuse ensuite.
- `strides` est non signé : les strides négatifs sont impossibles, alors que
  `proto.h` prévoit `int64_t`.
- `tensor_new` n'initialise pas les données.
- `tensor_data` ignore l'offset du tenseur, alors que `tensor_const_data` le prend en compte (n° 15).
- `offset` de `tensor_view` est compté depuis le début du storage (n° 14).
- `tensor_to` (changement de device) n'est pas écrite.
- Les opérations élément par élément ne diffusent pas d'elles-mêmes.
