---
title: Module tensor : forme, strides et offset en C
description: Représentation d'un tenseur dans libtorch : shape, strides, offset, calcul de la position d'un élément et contrôles de débordement.
---
# Module tensor

## Représentation

**Structure opaque**, comme `storage_t`. Les headers publics ne déclarent que
`typedef struct tensor tensor_t;`. La définition est dans
`tensor/include/private.h`, inclus seulement par les fichiers de la
bibliothèque (via `tensor/include/main.h`) : un utilisateur ne peut ni lire ni
écrire les champs, ni créer un `tensor_t` sur la pile. Il passe par les
accesseurs (`tensor_ndim`, `tensor_shape`, `tensor_strides`, `tensor_dtype`,
`tensor_offset`, `tensor_data`). Comme seule la bibliothèque écrit ces champs,
`shape` et `strides` ne changent pas après la création.

```c
struct tensor {
    storage_t *storage;
    uint64_t shape[MAX_NDIM];
    uint64_t strides[MAX_NDIM];
    uint8_t ndim;
    uint64_t offset;
    dtype_t dtype;
};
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

**Champs fixés à la création.** `tensor_new` et `tensor_view` calculent une
fois pour toutes `numel` (nombre d'éléments, 0 si vide) et `contiguous` (strides
en ordre ligne). Un dépassement du produit des dimensions fait échouer la
création. `tensor_numel` et `tensor_is_contiguous` ne font donc que lire ces
champs, sans parcourir `shape` ni `strides`. `shape` et `strides` ne changent
jamais après la création, sinon ces champs seraient périmés.

Les fonctions qui reçoivent un tenseur n'appellent pas `tensor_is_valid` : elles
appellent `tensor_usable(caller, tensor)` (`macros.h`), qui refuse un pointeur
`NULL` (`<caller>: tensor is NULL`). Le type opaque garantit que seule la
bibliothèque crée des tenseurs, donc qu'un pointeur non NULL est bien formé.
`tensor_is_valid` reste le contrôle complet, utilisé par les tests de cohérence.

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
(`neg`, `abs`, `log`, `exp`, `sqrt`, `square`, `sign`) et personnalisées sont décrites par des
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

- `tensor_reduce` (`reduce.c`) sert toutes les réductions : il parcourt les
  lignes à réduire, puis chaque ligne avec le stride de l'axe. Les indices de
  la ligne courante sont gardés dans un tableau que `line_start` avance à
  chaque ligne, avec retenue et en sautant l'axe réduit, comme
  `tensor_next_index`. Il est
  piloté par `tensor_reduce_t`, un enum ordinaire, et délègue chaque ligne à
  l'une de quatre fonctions :
  - `fold_line` (somme, produit, moyenne) combine les éléments avec
    `apply_op` et une opération binaire (`OP_ADD`, `OP_MUL`) ;
  - `pick_line` (max, min, argmax, argmin) garde un élément, choisi avec
    `apply_op` et une comparaison (`CMP_GT`, `CMP_LT`) ;
  - `truth_line` (any, all) teste `!= 0` sur chaque élément et s'arrête dès que
    le résultat est connu. Une ligne vide donne faux pour `any` et vrai pour
    `all`, et le résultat est un `bool` ;
  - `cmp_line` (`REDUCE_EQUAL`, `NE`, `GREATER`, `LESS`) compte les éléments qui
    vérifient la comparaison avec le paramètre `value` (un `double`, ignoré par
    les autres réductions) ; le résultat est un `int64`.

  Le calcul se fait dans un accumulateur `int64` ou `float64`, puis le résultat
  est converti. Une somme ou un produit d'entiers donne un `int64`. Pour ajouter
  une réduction, il suffit de l'ajouter à `tensor_reduce_t` et de la ranger dans
  l'une des quatre familles. Le dtype du résultat (`reduce_dtype`) et les
  contrôles (`check_reduce`) sont dans `reduce_check.c`.

  Sur un axe de taille 0, le résultat n'est pas toujours vide (`(0, 3)` réduit
  sur l'axe 0 donne 3 cases). La somme rend alors 0, le produit 1 et la moyenne
  `NaN`, sans lire de donnée. Max, min, argmax et argmin n'ont aucune valeur à
  rendre : `check_reduce` les refuse avec `axis A is empty`.
- La diffusion ne crée que des vues, avec un stride nul sur les dimensions
  répétées.
- `matmul` et `dot` partagent un même moteur (`matmul.c`). Les deux opérandes
  sont d'abord copiés dans des tableaux contigus de 8 octets par élément
  (`int64_t` pour un résultat entier, `double` pour un flottant), ce qui règle
  les strides une seule fois. Le produit se fait ensuite dans l'ordre `i, k, j` :
  `b` et le résultat sont lus ligne par ligne, ce qui ménage le cache. Les sommes
  entières bouclent modulo 2^64, et les sommes flottantes ajoutent les termes
  dans l'ordre croissant de `k`. Le coût est un tampon temporaire de
  `8 * (|a| + |b| + |résultat|)` octets. Il n'y a ni découpage par blocs ni
  multithread (voir `bench/` pour les mesures).

## Limites actuelles

- `strides` est non signé : les strides négatifs sont impossibles, alors que
  `proto.h` prévoit `int64_t`.
- `tensor_new` n'initialise pas les données.
- `tensor_data` ignore l'offset du tenseur, alors que `tensor_const_data` le prend en compte (n° 15).
- `tensor_to` (changement de device) n'est pas écrite.
- Les opérations élément par élément ne diffusent pas d'elles-mêmes.
