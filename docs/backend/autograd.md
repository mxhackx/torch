---
title: Module autograd de libtorch : graphe de calcul, nœuds et comptage de références
description: Conception du module autograd de libtorch en C : graphe construit à l'exécution, nœud à parents flexibles, constantes en feuilles de rang 0, mode sans gradient par thread et libération itérative.
---
# Module autograd

## État

Le module est complet pour le calcul du gradient : le nœud, les feuilles, le
comptage de références, le mode sans gradient, **27 opérations** de base,
**38 opérations fusionnées** (9 activations, 29 pertes) et la **rétropropagation**
(`autograd_backward`) avec une règle de dérivation par opération.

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
| puissance, extrema et produits | `pow`, `maximum`, `minimum`, `matmul`, `dot` |
| fonctions | `neg`, `abs`, `log`, `exp`, `sqrt`, `square`, `sign` |
| réductions | `sum`, `mean`, `max`, `min` |
| forme | `transpose`, `unsqueeze`, `squeeze`, `expand`, `contiguous`, `cast` |

## Liste des opérations

Toutes les opérations viennent d'une liste X-macro, `include/ag_op_list.def`, qui
réunit `ag_base_op_list.def` (les 27 opérations de base) et `ag_fused_op_list.def`
(les activations et les pertes). Chaque ligne est `AG_OP(genre, nom, ENUM)`.
`struct.h` en tire les constantes `AG_<ENUM>` de `autograd_op_t` et `proto.h` les
prototypes `autograd_<nom>`. Les fonctions des opérations de base restent écrites
à la main (`arithmetic.c`, `binary.c`...) ; celles des activations et des pertes
sont générées.

## Activations et pertes fusionnées

Une activation ou une perte n'est pas décomposée en opérations du graphe : elle
devient **un seul nœud**, dont la valeur vient de `activation_<nom>` ou
`loss_<nom>` et dont la dérivée viendra de `activation_<nom>_grad` ou
`loss_<nom>_grad`. `autograd` dépend donc de `activation` et de `loss`, jamais
l'inverse.

Chaque module tient sa propre liste : `activation/include/activation_op_list.def`
(`ACTIVATION_OP`) et `loss/include/loss_op_list.def` (`LOSS_OP`). Ajouter une
activation ou une perte se fait dans la liste de son module. `autograd` les
fusionne dans `include/ag_fused_op_list.def`, qui les réécrit en
`AG_OP(genre, nom, ENUM)` (le genre reçoit le préfixe `ACT_` ou `LOSS_`). Cette
liste génère, selon le fichier qui l'inclut :

| Fichier | Génère |
| --- | --- |
| `struct.h` | les constantes `AG_<ENUM>` de `autograd_op_t` |
| `proto.h` | les prototypes `autograd_<nom>` et `autograd_loss_<nom>` |
| `activations.c`, `losses.c` | les fonctions du graphe |
| `rules.c` | une règle de rétropropagation par opération et la table `autograd_fused_rule` |

Le **genre** fixe la signature et les parents (`ACT_0`, `ACT_1`, `ACT_ROWS`,
`LOSS_L0`, `LOSS_L1`, ...).

- **Paramètres réels** (`alpha`, `delta`, `margin`...) : constantes de rang 0,
  parents après les opérandes. `autograd_fused` les crée, puis rend sa référence
  quand le nœud les a retenues.
- **Réduction** : mémorisée dans `axes[0]`. Les fonctions du graphe la prennent en
  `int` pour ne pas inclure `loss/struct.h` dans un en-tête d'`autograd` ; les
  constantes `REDUCTION_*` conviennent.
- **Règle** `bool rule(node, parent, &out)` : calcule la contribution d'un parent
  à partir de `node->grad`, le gradient amont. Une activation multiplie sa dérivée
  par l'amont ; softmax et log-softmax appellent directement leur produit
  jacobienne-vecteur. Pour une perte, la dérivée est multipliée par l'amont
  (scalaire, ou gagnant un axe de taille 1 quand la perte par ligne a perdu la
  dernière dimension). Une **cible**, un **poids** ou une **constante** ne reçoit
  jamais de gradient (`out` vaut `NULL`).
- **Triplet** : `loss_triplet_grad` a la forme `(3, n)` ; la règle en extrait la
  ligne du parent demandé et la remet à sa forme.

## Rétropropagation

`autograd_backward(root)` dérive une racine à un seul élément (une perte) par
rapport à toutes les feuilles qui demandent un gradient.

1. **Collecte** (`collect.c`) : `autograd_collect` liste les nœuds atteignables
   depuis la racine qui ont `requires_grad`, par **id décroissant**. Un parent a
   toujours un id plus petit que son enfant : en parcourant les ids dans l'ordre
   décroissant, un nœud est traité après tous ceux qui en dépendent, donc quand son
   gradient est complet. Un tas max (ordonné par id) évite de trier à la fin ; un
   nœud atteint par plusieurs chemins entre plusieurs fois dans le tas, et ses
   copies sortent à la suite : on les ignore en comparant au dernier nœud sorti.
2. **Remise à zéro** : le gradient des nœuds intermédiaires est effacé (une
   seconde passe repart de zéro) ; celui des feuilles s'accumule d'une passe à
   l'autre, `autograd_zero_grad` le remet à zéro.
3. **Graine** : la racine reçoit un gradient de 1.
4. **Propagation** (`apply.c`) : pour chaque nœud, `autograd_apply_rule` choisit la
   règle de son op et ajoute la contribution de chaque parent qui demande un
   gradient avec `autograd_accumulate`.

`autograd_accumulate` crée le gradient (une copie contiguë) à la première
contribution, puis le remplace par la somme : jamais de modification en place,
donc jamais de gradient partagé par erreur. Une contribution d'un autre dtype est
convertie vers celui du nœud, une forme différente est refusée.

### Règles

Une règle a la forme `bool rule(node, parent, &out)` et rend la contribution du
parent, **à la forme du parent**. Les règles des opérations de base sont rangées
par famille :

| Fichier | Opérations | Formule |
| --- | --- | --- |
| `rule_arith.c` | add, sub, mul, div, mod | g, ±g, g·autre, g/b et −g(a/b)/b, −g·trunc(a/b) |
| `rule_extrema.c` | pow, maximum, minimum | g·b·a^(b−1) et g·a^b·log a ; le gagnant reçoit g, moitié chacun à égalité |
| `rule_unary.c` | neg, abs, log, exp, sqrt | −g, g·signe a, g/a, g·exp a, g/(2√a) |
| `rule_product.c` | square, sign, dot, matmul | 2a·g, aucun gradient, g·autre, g·Bᵀ et Aᵀ·g |
| `rule_reduce.c` | sum, mean, max, min | g recopié sur l'axe, divisé par la taille ; max et min : aux éléments extrêmes, partagé en cas d'égalité |
| `rule_shape.c` | transpose, unsqueeze, squeeze, expand | transposée, remise en forme, somme des axes diffusés |
| `rule_copy.c` | contiguous, cast | g tel quel, reconverti vers le dtype d'entrée |

- **Diffusion inverse** : quand un opérande a été diffusé, sa contribution a la
  forme du résultat. `autograd_unbroadcast` somme les axes en tête en trop, puis
  les axes où le parent vaut 1. `autograd_rule_finish` l'applique à la fin d'une règle.
- **Matmul** : un vecteur est traité comme une ligne (premier opérande) ou une
  colonne (second), et le gradient amont prend la forme (lignes, colonnes).
- **Opérations fusionnées** : leurs règles sont dans `rules.c` (voir plus haut).
- **Sans gradient** : `sign`, une cible, un poids et une constante ne reçoivent
  rien (`out` vaut `NULL`).

## Fichiers

| Fichier | Contenu |
| --- | --- |
| `new.c` | `autograd_node_new` (seule, avec sa validation `static`) |
| `release.c` | `autograd_retain`, `autograd_release` |
| `leaf.c` | `autograd_leaf`, `autograd_constant`, `autograd_value`, `autograd_grad` |
| `state.c` | `autograd_next_id`, `autograd_set_grad_enabled`, `autograd_is_grad_enabled` |
| `record.c` | `autograd_record`, `autograd_binary_op`, `autograd_unary_op`, `autograd_reduce_op` |
| `arithmetic.c` | `add`, `sub`, `mul`, `div`, `mod` |
| `binary.c` | `pow`, `maximum`, `minimum`, `matmul`, `dot` |
| `elementwise.c` | `neg`, `abs`, `log`, `exp`, `sqrt` |
| `unary.c` | `square`, `sign`, `squeeze`, `contiguous` |
| `reductions.c` | `sum`, `mean`, `max`, `min` |
| `shape.c` | `transpose`, `unsqueeze`, `expand`, `cast` |
| `fused.c` | `autograd_fused`, `autograd_check_operands` |
| `activations.c` | les activations, générées par `ag_fused_op_list.def` |
| `losses.c` | les pertes, générées par `ag_fused_op_list.def` |
| `rules.c` | les règles de rétropropagation fusionnées et `autograd_fused_rule` |
| `collect.c` | `autograd_collect` (tas max par id) |
| `accumulate.c` | `autograd_accumulate`, `autograd_zero_grad` |
| `apply.c` | `autograd_apply_rule` : choisit la règle d'un nœud |
| `backward.c` | `autograd_backward` |
| `rule_util.c` | `autograd_unbroadcast`, `autograd_reshape_like`, `autograd_scalar_like`, `autograd_rule_finish` |
| `rule_*.c` | règles des opérations de base, par famille |
