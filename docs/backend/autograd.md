---
title: Module autograd de libtorch : graphe de calcul, nœuds et comptage de références
description: Conception du module autograd de libtorch en C : graphe construit à l'exécution, nœud à parents flexibles, constantes en feuilles de rang 0, mode sans gradient par thread et libération itérative.
---
# Module autograd

## État

Le module est en cours d'écriture. Sont en place : le nœud, les feuilles, le
comptage de références, le compteur d'identifiants et le mode sans gradient.
Les opérations différentiables et la rétropropagation viennent ensuite.
`proto.h` liste les prototypes prévus (`autograd_add`, `autograd_matmul`,
`autograd_backward`, etc.).

## Principe

Comme PyTorch, le graphe est construit **à l'exécution** : chaque opération
calcule sa valeur avec la fonction `tensor_*` correspondante et crée un nœud
qui garde ses parents et son `op`. Rien n'est calculé pour le gradient à ce
moment. `autograd_backward` parcourra ensuite le graphe en sens inverse, et
chaque nœud appliquera la règle de son `op` (un `switch`, pas de pointeur de
fonction).

## Le nœud

`autograd_node_t` (`include/struct.h`) fait **40 octets** d'en-tête, sans
padding, suivis de ses parents.

| Champ | Rôle |
| --- | --- |
| `value`, `grad` | résultat et gradient accumulé (`NULL` avant `backward`) |
| `id` | numéro de création ; `backward` parcourra les `id` décroissants |
| `refcount` | nombre de références au nœud |
| `op` | opération qui a produit le nœud |
| `keepdim`, `requires_grad` | drapeaux |
| `nparents`, `naxes`, `axes[4]` | nombre de parents, axes mémorisés (réduction, transposition) |
| `parents[]` | les parents, **tableau flexible** en fin de structure |

- **Parents flexibles** : le nœud et ses parents sont alloués en un seul bloc
  (`calloc(1, sizeof(node) + n * sizeof(void *))`). Un nœud peut avoir jusqu'à
  `AUTOGRAD_MAX_PARENTS` = 128 parents sans coûter 1 Ko aux nœuds qui n'en ont
  que deux. Un nœud ne se copie donc jamais par valeur.
- **Disposition** : les champs vont du plus gros au plus petit. `parents[]`
  doit commencer sur un multiple de 8 (alignement d'un pointeur) ; les quatre
  octets qui restaient avant servent aux axes.
- **Pas de champ `scalar`** : une constante (`a * 2.0`) est une **feuille de
  rang 0** sans gradient (`autograd_constant`). Toutes les opérations sont donc
  binaires ou unaires sur des nœuds, et la diffusion de `tensor` s'applique.

## Propriété et références

- Un nœud **possède** son `value` et son `grad`. `autograd_node_new` et
  `autograd_leaf` prennent possession du tenseur reçu **même en cas d'échec** :
  l'appelant ne le libère jamais lui-même après l'appel.
- Chaque parent est retenu à la création du nœud (`refcount + 1`) et relâché à
  sa libération : un parent survit tant qu'un enfant l'utilise.
- **Libération itérative** (`autograd_release`) : une chaîne de centaines de
  milliers de nœuds ne consomme pas la pile. Les nœuds morts forment une liste
  chaînée dont le lien réutilise le champ `grad`, déjà libéré : aucune
  allocation, donc aucune erreur possible pendant une libération. Un parent
  partagé n'est libéré qu'une fois.
- Les références ne sont pas atomiques : un graphe ne se partage pas entre
  threads sans verrou.

## Feuilles

`autograd_leaf(value, requires_grad)` crée une feuille. `requires_grad` exige un
dtype **flottant** (un gradient d'entier n'a pas de sens) ; un entier ou un
booléen reste possible pour une donnée (des classes, un masque).

## État par thread

`state.c` garde deux variables `static _Thread_local` :

- le compteur d'`id` : strictement croissant, le premier vaut 1 (0 est
  réservé) ;
- le mode gradient, **activé par défaut**. `autograd_set_grad_enabled(false)`
  renvoie l'état précédent, ce qui permet d'imbriquer des sections sans
  gradient et de les restaurer. Un nouveau thread repart avec le graphe
  activé. Le mode agit sur la création des nœuds, jamais sur `backward`.

## Fichiers

| Fichier | Contenu |
| --- | --- |
| `new.c` | `autograd_node_new` (seule, avec sa validation `static`) |
| `release.c` | `autograd_retain`, `autograd_release` |
| `leaf.c` | `autograd_leaf`, `autograd_constant`, `autograd_value`, `autograd_grad` |
| `state.c` | `autograd_next_id`, `autograd_set_grad_enabled`, `autograd_is_grad_enabled` |
