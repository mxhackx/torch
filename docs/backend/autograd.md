---
title: Module autograd de libtorch : graphe de calcul, nœuds et comptage de références
description: Conception du module autograd de libtorch en C : graphe construit à l'exécution, nœud à parents flexibles, constantes en feuilles de rang 0, mode sans gradient par thread et libération itérative.
---
# Module autograd

## État

Le module est en cours d'écriture. Sont en place : le nœud, les feuilles, le
comptage de références, le compteur d'identifiants, le mode sans gradient et
**23 opérations** qui construisent le graphe. La rétropropagation
(`autograd_backward` et les règles de dérivation) vient ensuite.
`maximum`, `minimum`, `square` et `sign` attendent les fonctions `tensor_*`
du même nom, déclarées mais pas encore écrites (issue n° 20).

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

## Opérations

Chaque opération calcule sa valeur avec la fonction `tensor_*` correspondante,
puis range le résultat dans le graphe. Quatre fonctions internes (`record.c`)
portent tout le travail commun ; les opérations publiques tiennent en une ligne.

| Fonction interne | Rôle |
| --- | --- |
| `autograd_record` | décide : nœud d'opération, ou simple feuille |
| `autograd_binary_op` | `fn(a, b)` puis `record`, 2 parents |
| `autograd_unary_op` | `fn(a)` puis `record`, 1 parent |
| `autograd_reduce_op` | normalise l'axe, `fn(a, axis, keepdim)` puis `record`, mémorise `axes[0]` et `keepdim` |

- **Diffusion** : les opérations arithmétiques appellent les variantes
  `tensor_*_broadcast`, car `tensor_add` et ses voisines exigent des formes
  identiques. Une constante de rang 0 se diffuse donc sur n'importe quelle forme.
- **Sans graphe** : si le mode gradient est coupé, ou si aucun parent n'a
  `requires_grad`, le résultat est une **feuille** sans parents. Rien n'est
  retenu, et les parents peuvent être libérés aussitôt (inférence).
- **Axes** : `sum`, `mean`, `max` et `min` mémorisent l'axe normalisé (un axe
  négatif compte depuis la fin) ; `transpose` en mémorise deux, `unsqueeze` un.
  `expand` et `cast` relisent la forme et le dtype d'origine dans leur parent.
- **Vues** : `transpose`, `unsqueeze`, `squeeze`, `expand` et `contiguous`
  renvoient des vues qui partagent le `storage` du parent. Les opérations
  en place sont interdites sur un tenseur du graphe, ce qui rend ce partage sûr.
- **Erreurs** : un opérande `NULL` est nommé (`autograd_add: first operand is
  NULL`). Si le calcul de `tensor` échoue, son message remonte tel quel et
  aucun parent n'est retenu.

| Famille | Fonctions |
| --- | --- |
| arithmétique | `add`, `sub`, `mul`, `div`, `mod` |
| puissance et produits | `pow`, `matmul`, `dot` |
| fonctions | `neg`, `abs`, `log`, `exp`, `sqrt` |
| réductions | `sum`, `mean`, `max`, `min` |
| forme | `transpose`, `unsqueeze`, `squeeze`, `expand`, `contiguous`, `cast` |

## Fichiers

| Fichier | Contenu |
| --- | --- |
| `new.c` | `autograd_node_new` (seule, avec sa validation `static`) |
| `release.c` | `autograd_retain`, `autograd_release` |
| `leaf.c` | `autograd_leaf`, `autograd_constant`, `autograd_value`, `autograd_grad` |
| `state.c` | `autograd_next_id`, `autograd_set_grad_enabled`, `autograd_is_grad_enabled` |
| `record.c` | `autograd_record`, `autograd_binary_op`, `autograd_unary_op`, `autograd_reduce_op` |
| `arithmetic.c` | `add`, `sub`, `mul`, `div`, `mod` |
| `binary.c` | `pow`, `matmul`, `dot` |
| `elementwise.c` | `neg`, `abs`, `log`, `exp`, `sqrt` |
| `unary.c` | `squeeze`, `contiguous` |
| `reductions.c` | `sum`, `mean`, `max`, `min` |
| `shape.c` | `transpose`, `unsqueeze`, `expand`, `cast` |
