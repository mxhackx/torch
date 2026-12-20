# Problèmes connus

Afficher dans le terminal : `make issues` (à la racine).
Les issues GitHub sont créées à partir de ce fichier à chaque push sur `main`
(`make issues-preview` pour voir le résultat sans rien envoyer).
Dernière vérification : 2026-12-20.

## Ouverts

| N° | Gravité | Erreur | Lignes | Correctifs possibles | Tests |
| --- | --- | --- | --- | --- | --- |
| 4 | Conception | `strides` est non signé : strides négatifs impossibles, branche jamais exécutée | [struct.h:36](api/src/tensor/include/struct.h#L36), [check_layout.c:49](api/src/tensor/check_layout.c#L45) | Passer `strides` en `int64_t`, ou supprimer la branche | Aucun : cas impossible à écrire avec un type non signé |
| 5 | Conception | Les données d'un nouveau tenseur ne sont pas initialisées | [new.c:71](api/src/tensor/new.c#L71) | Appeler `storage_zero` après `storage_new`, ou le documenter comme voulu | Aucun : comportement à décider |
| 6 | Mineur | Un compteur de références saturé est quand même décrémenté | [lifecycle.c:16](api/src/storage/lifecycle.c#L16), [lifecycle.c:49](api/src/storage/lifecycle.c#L49) | Dans `storage_release`, ignorer `SIZE_MAX` | Aucun : `storage::retain_saturates` ne teste que `storage_retain` |
| 9 | Bug | Les accesseurs renvoient `(-1)` en cas d'erreur, sur des types non signés, un enum ou un pointeur : valeur ambiguë (255, `SIZE_MAX`…) | [getters.c:30](api/src/tensor/getters.c#L30), [getters.c:44](api/src/tensor/getters.c#L44), [getters.c:58](api/src/tensor/getters.c#L58), [getters.c:72](api/src/tensor/getters.c#L72), [metadata.c:17](api/src/tensor/metadata.c#L17) | Retourner `0` ou `NULL`, ou ajouter un paramètre de sortie et retourner `bool` | Aucun : les tests vérifient seulement le message |
| 11 | Mineur | `tensor_is_contiguous` écrit une erreur pour un simple « non » | [contiguous.c:28](api/src/tensor/contiguous.c#L28) | Retirer le `set_error` : un « non » n'est pas une erreur | Aucun |
| 14 | Conception | `tensor_view` compte `offset` depuis le début du storage et ignore l'`offset` du tenseur source : une vue d'une vue pointe au mauvais endroit | [view.c:59](api/src/tensor/view.c#L59) | Ajouter `tensor->offset` à `offset`, ou documenter que `offset` est absolu | Aucun : comportement à décider |
| 15 | Conception | `tensor_data` ignore l'offset du tenseur (une vue pointe sur le début du storage), alors que `tensor_const_data` le prend en compte | [getters.c:17](api/src/tensor/getters.c#L17) | Ajouter l'offset comme dans `tensor_const_data`, ou documenter la différence | Aucun : comportement à décider |
| 17 | Conception | `tensor_div` sur deux entiers tronque vers zéro et `tensor_mod` donne un reste de même signe que `a` (`fmod`) : PyTorch fait une division vraie (float32) et un reste de même signe que `b` | [binary_op_list.def:19](api/src/tensor/include/binary_op_list.def#L19), [binary_op_list.def:20](api/src/tensor/include/binary_op_list.def#L20) | Décider de la convention ; adapter `op_int_div`, `op_int_mod` et le calcul flottant | `tensor_binary_ops::div_and_mod_int32_truncate_toward_zero` documente le comportement actuel |
| 19 | Mineur | `my_min` et `my_max` ne sont pas `static` (et `my_max` n'est jamais appelée) : noms génériques qui risquent d'entrer en conflit dans la bibliothèque | [diag.c:14](api/src/linalg/diag.c#L14), [diag.c:26](api/src/linalg/diag.c#L26) | Les passer en `static`, supprimer `my_max`, ou les mettre dans un fichier commun | Aucun |
| 20 | Conception | Des prototypes sont déclarés sans être écrits (`tensor_sign`…, une grande partie de `linalg`, `stats`, `random`, `proba`) : un appel donne une erreur à l'édition de liens | [proto.h:302](api/src/tensor/include/proto.h#L302), [proto.h:11](api/src/linalg/include/proto.h#L11) | Écrire les fonctions, ou commenter les prototypes tant qu'elles n'existent pas (comme `tensor_to`) | Aucun : visible à l'édition de liens d'un appelant |
| 21 | Conception | `include/main.h` ne déclare pas le module `linalg` : `linalg_eye` et `linalg_diag` sont exportées mais pas visibles avec `#include "main.h"` | [proto.h:5](api/include/proto.h#L5) | Ajouter l'inclusion de `linalg/include/proto.h` (demande l'accord de l'auteur, c'est un `.h`) | Aucun : les tests incluent directement le `proto.h` de `linalg` |
| 23 | Bug | `apply_op` convertit un résultat flottant en `int64_t` avant `tensor_store_value` : `(int64_t)NaN` ou `(int64_t)inf` est un comportement indéfini (ex. `log(-1)`) | [dtype.c:118](api/src/tensor/dtype.c#L118), [dtype.c:125](api/src/tensor/dtype.c#L125) | Passer `0` quand `dtype_is_float(out_dtype)`, ou réutiliser `to_int` de `convert.c` | Aucun : le comportement indéfini n'est pas signalé par `-fsanitize=undefined` seul (`float-cast-overflow` n'est pas activé) |
| 24 | Mineur | Avertissements : `tensor_broadcast_shape` reçoit des pointeurs de signe différent (`int64_t`/`uint64_t`) | [broadcast.c:140](api/src/tensor/broadcast.c#L140) | Aligner les types avec le prototype | Aucun : visible à la compilation (`make`) |
| 25 | Mineur | Avertissements : une affectation retire le `const` d'un pointeur | [allclose.c:34](api/src/tensor/allclose.c#L34), [allclose.c:35](api/src/tensor/allclose.c#L35) | Déclarer les pointeurs `const` | Aucun : visible à la compilation (`make`) |

## Résolus

| N° | Erreur | Correctif |
| --- | --- | --- |
| 22 | `check_tensor_layout` refusait les tenseurs vides (`return false;`) et `tensor_new` acceptait `{0, UINT64_MAX}` que `tensor_is_valid` refusait | Le cas vide est réglé avant la boucle des strides : valide si le storage est vide ; 19 tests de tenseurs vides repassent |
| 12 | `tensor_get` et `tensor_set` dupliquaient le calcul de la position | Fonction commune `tensor_position` (`position.c`) |
| 7 | Avertissements signé / non signé dans `get.c` et `set.c` | Disparus avec le refactor de `tensor_position` |
| 16 | `%d` utilisé avec un `size_t` dans les messages d'erreur de `get.c` | Disparu avec le refactor (`%zu`) |
| 8 | Variable `data` inutilisée dans `shape_info.c` | Supprimée |
| 18 | `linalg_diag` ignorait son paramètre `k` | `k` géré par `linalg_diag` et `linalg_diagonal` (diagonales décalées), avec `test_linalg_diag_k.c` |
| 3 | `tensor_new` acceptait une dimension supérieure à `INT64_MAX` dans un tenseur vide, que `tensor_is_valid` refusait | Contrôle `dim - 1 > INT64_MAX` supprimé de `check_tensor_layout` : les dépassements restent détectés par les contrôles de stride et de taille du storage |
| 10 | `tensor_strides` retournait `const int64_t *` pour un tableau `uint64_t` | Type de retour passé en `const uint64_t *` (`getters.c`, `proto.h`) |
| 1 | Prototype de `tensor_get` différent de sa définition | `size_t indices_len` ajouté dans `proto.h` |
| 13 | `set_errot` au lieu de `set_error` dans `getters.c` : symbole manquant à l'édition de liens | Nom corrigé |
| - | `dtype_promote` retournait 0 (aussi `DT_BOOL`) pour un dtype invalide | Retourne -1 |
| 2 | Division par zéro quand une dimension vaut 1 | `check_tensor_layout` ignore les dimensions de taille 1 |
| - | `storage_data` : header et définition différents | Prototypes alignés dans `storage/include/proto.h` |

## Tenir ce fichier à jour

- Un problème par ligne, dans les mêmes colonnes. Écrire `\|` pour une barre
  verticale.
- Colonne « Tests » : les tests qui échouent à cause du problème, ou pourquoi
  il n'y en a pas.
- Quand un problème est corrigé, déplacer sa ligne dans « Résolus » sans
  réutiliser son numéro.
- Si le code bouge, corriger les numéros de lignes.
