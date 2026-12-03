---
title: Module tensor : forme, strides et offset en C
description: Représentation d'un tenseur dans libbackend : shape, strides, offset, calcul de la position d'un élément et contrôles de débordement.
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

`tensor_is_valid` calcule le plus grand index accessible et vérifie qu'il tient
dans le storage. Les multiplications et additions sont contrôlées contre le
débordement. `tensor_get` appelle cette vérification à chaque lecture : c'est
sûr, mais cela a un coût dans une boucle.

## Vues

`tensor_view` (`view.c`) crée un tenseur qui partage le storage de la source :
le compteur de références monte de 1, et `tensor_release` le rend. La vue doit
tenir dans le storage : l'étendue (dernier index accessible + 1), multipliée
par la taille d'un élément puis ajoutée à l'offset, est comparée à la taille du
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

Les opérations sont décrites par deux listes X-macro, comme les dtypes :
`binary_op_list.def` (`add`, `sub`, `mul`, `div`, `mod`, `pow`) et
`unary_op_list.def` (`neg`, `abs`, `log`, `exp`, `sqrt`). Chaque ligne donne
l'énumération, le nom, un calcul pour les entiers (`int64_t`) et un calcul pour
les flottants (`double`) ; une liste unaire ajoute le dtype du résultat (`SAME`
ou `FLOAT`). La même ligne génère :

- la constante de `tensor_op_t` ou `tensor_unary_op_t` (`struct.h`) ;
- le prototype `tensor_<nom>` (`proto.h`) ;
- la fonction `tensor_<nom>` (`operations.c`, `unary_ops.c`), qui passe son nom
  au moteur pour que les messages d'erreur citent la bonne fonction ;
- le calcul lui-même, dans le `switch` de `apply_binary` (`elementwise.c`) ou
  d'`apply_unary` (`unary.c`).

Ajouter une opération revient donc à ajouter une ligne dans la liste.

Les moteurs `tensor_elementwise` et `tensor_unary` vérifient les arguments,
créent le résultat contigu (dtype promu pour le binaire, `SAME` ou `FLOAT` pour
l'unaire), parcourent les éléments avec leurs strides (`tensor_byte_offset`,
`tensor_next_index`), lisent chaque valeur en entier et en flottant
(`tensor_load_value`), appliquent l'opération, puis écrivent au format du
résultat (`tensor_store_value`). Les deux calculs sont faits à chaque élément ;
seul celui qui correspond au dtype du résultat est écrit. Il n'y a pas de
diffusion : les shapes doivent être égales.

Les calculs entiers évitent les comportements indéfinis : l'addition, la
soustraction, la multiplication et la puissance se font en `uint64_t` puis
reviennent en `int64_t` (débordement modulo 2^64) ; `op_int_div` et `op_int_mod`
(`int_math.c`) traitent `INT64_MIN / -1`. Un diviseur entier nul est refusé par
le moteur avant le calcul. En flottant, les résultats suivent PyTorch : `inf`,
`-inf` et `NaN` sans erreur.

### Opérations personnalisées

`BINARY_OP_CUSTOM` et `UNARY_OP_CUSTOM` déclarent dans la liste une opération
dont les calculs viennent de l'appelant. Seule la constante d'énumération est
générée : `tensor_custom_binary_op` et `tensor_custom_unary_op` (`custom_ops.c`)
sont écrites à la main, avec un paramètre `fns` en plus. Les moteurs reçoivent
ce paramètre : `NULL` pour une opération de la liste, non nul (avec `i` et `f`
non nuls) pour l'opération personnalisée, et refusent toute autre combinaison.
Les macros `BINARY_OP_CUSTOM` et `UNARY_OP_CUSTOM` sont définies à vide par la
liste si l'inclusion ne les définit pas.

## Limites actuelles

- Division par zéro dans `check_tensor_layout` quand une dimension vaut 1.
- `tensor_new` accepte une dimension supérieure à `INT64_MAX` dans un tenseur
  vide, que `tensor_is_valid` refuse ensuite.
- `strides` est non signé : les strides négatifs sont impossibles, alors que
  `proto.h` prévoit `int64_t`.
- `tensor_new` n'initialise pas les données.
- `tensor_data` ignore l'offset du tenseur, alors que `tensor_const_data` le prend en compte (n° 15).
- `offset` de `tensor_view` est compté depuis le début du storage (n° 14).
- La plupart des fonctions déclarées dans `proto.h` ne sont pas encore écrites.
