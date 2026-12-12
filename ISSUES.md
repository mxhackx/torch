# Problèmes connus

Afficher dans le terminal : `make issues` (à la racine).
Les issues GitHub sont créées à partir de ce fichier à chaque push sur `main`
(`make issues-preview` pour voir le résultat sans rien envoyer).
Dernière vérification : 2026-12-13.

## Ouverts

| N° | Gravité | Erreur | Lignes | Correctifs possibles | Tests |
| --- | --- | --- | --- | --- | --- |
| 4 | Conception | `strides` est non signé : strides négatifs impossibles, branche jamais exécutée | [struct.h:36](api/src/tensor/include/struct.h#L36), [check_layout.c:45](api/src/tensor/check_layout.c#L45) | Passer `strides` en `int64_t`, ou supprimer la branche | Aucun : cas impossible à écrire avec un type non signé |
| 5 | Conception | Les données d'un nouveau tenseur ne sont pas initialisées | [new.c:70](api/src/tensor/new.c#L70) | Appeler `storage_zero` après `storage_new`, ou le documenter comme voulu | Aucun : comportement à décider |
| 6 | Mineur | Un compteur de références saturé est quand même décrémenté | [lifecycle.c:16](api/src/storage/lifecycle.c#L16), [lifecycle.c:49](api/src/storage/lifecycle.c#L49) | Dans `storage_release`, ignorer `SIZE_MAX` | Aucun : `storage::retain_saturates` ne teste que `storage_retain` |
| 7 | Mineur | Avertissements : comparaisons signé et non signé | [get.c:51](api/src/tensor/get.c#L51), [set.c:49](api/src/tensor/set.c#L49), [set.c:51](api/src/tensor/set.c#L51) | `size_t i` pour la boucle ; convertir `shape[i]` en `int64_t` | Aucun : visible à la compilation (`make`) |
| 8 | Mineur | Avertissement : variable `data` inutilisée | [shape_info.c:61](api/src/tensor/shape_info.c#L61) | Supprimer la déclaration | Aucun : visible à la compilation (`make`) |
| 9 | Bug | Les accesseurs renvoient `(-1)` en cas d'erreur, sur des types non signés, un enum ou un pointeur : valeur ambiguë (255, `SIZE_MAX`…) | [getters.c:33](api/src/tensor/getters.c#L33), [getters.c:49](api/src/tensor/getters.c#L49), [getters.c:65](api/src/tensor/getters.c#L65), [getters.c:81](api/src/tensor/getters.c#L81), [metadata.c:18](api/src/tensor/metadata.c#L18) | Retourner `0` ou `NULL`, ou ajouter un paramètre de sortie et retourner `bool` | Aucun : les tests vérifient seulement le message |
| 11 | Mineur | `tensor_is_contiguous` écrit une erreur pour un simple « non » | [contiguous.c:28](api/src/tensor/contiguous.c#L28) | Retirer le `set_error` : un « non » n'est pas une erreur | Aucun |
| 12 | Conception | `tensor_get` et `tensor_set` dupliquent le calcul de la position (une soixantaine de lignes) | [get.c:16](api/src/tensor/get.c#L16), [set.c:16](api/src/tensor/set.c#L16) | Extraire une fonction commune (demande un prototype dans `proto.h`) | Aucun : les tests couvrent les deux |
| 14 | Conception | `tensor_view` compte `offset` depuis le début du storage et ignore l'`offset` du tenseur source : une vue d'une vue pointe au mauvais endroit | [view.c:59](api/src/tensor/view.c#L59) | Ajouter `tensor->offset` à `offset`, ou documenter que `offset` est absolu | Aucun : comportement à décider |
| 15 | Conception | `tensor_data` ignore l'offset du tenseur (une vue pointe sur le début du storage), alors que `tensor_const_data` le prend en compte | [getters.c:19](api/src/tensor/getters.c#L19) | Ajouter l'offset comme dans `tensor_const_data`, ou documenter la différence | Aucun : comportement à décider |
| 16 | Mineur | Avertissements : `%d` utilisé avec un `size_t` dans les messages d'erreur | [get.c:52](api/src/tensor/get.c#L52), [get.c:58](api/src/tensor/get.c#L58), [get.c:62](api/src/tensor/get.c#L62) | Utiliser `%zu` (et vérifier `set.c`) | Aucun : visible à la compilation (`make`) |
| 17 | Conception | `tensor_div` sur deux entiers tronque vers zéro et `tensor_mod` donne un reste de même signe que `a` (`fmod`) : PyTorch fait une division vraie (float32) et un reste de même signe que `b` | [binary_op_list.def:19](api/src/tensor/include/binary_op_list.def#L19), [binary_op_list.def:20](api/src/tensor/include/binary_op_list.def#L20) | Décider de la convention ; adapter `op_int_div`, `op_int_mod` et le calcul flottant | `tensor_binary_ops::div_and_mod_int32_truncate_toward_zero` documente le comportement actuel |
| 18 | Mineur | `linalg_diag` ignore son paramètre `k` : seule la diagonale principale est traitée | [diag.c:41](api/src/linalg/diag.c#L41) | Retirer `k` du prototype et de la définition, ou implémenter la diagonale décalée | Aucun : visible à la compilation (`make`, `-Wunused-parameter`) |
| 19 | Mineur | `my_min` et `my_max` ne sont pas `static` (et `my_max` n'est jamais appelée) : noms génériques qui risquent d'entrer en conflit dans la bibliothèque | [diag.c:14](api/src/linalg/diag.c#L14), [diag.c:26](api/src/linalg/diag.c#L26) | Les passer en `static`, supprimer `my_max`, ou les mettre dans un fichier commun | Aucun |
| 20 | Conception | Des prototypes sont déclarés sans être écrits (`tensor_sign`…, une grande partie de `linalg`, `stats`, `random`, `proba`) : un appel donne une erreur à l'édition de liens | [proto.h:302](api/src/tensor/include/proto.h#L302), [proto.h:11](api/src/linalg/include/proto.h#L11) | Écrire les fonctions, ou commenter les prototypes tant qu'elles n'existent pas (comme `tensor_to`) | Aucun : visible à l'édition de liens d'un appelant |
| 21 | Conception | `include/main.h` ne déclare pas le module `linalg` : `linalg_eye` et `linalg_diag` sont exportées mais pas visibles avec `#include "main.h"` | [proto.h:5](api/include/proto.h#L5) | Ajouter l'inclusion de `linalg/include/proto.h` (demande l'accord de l'auteur, c'est un `.h`) | Aucun : les tests incluent directement le `proto.h` de `linalg` |

## Résolus

| N° | Erreur | Correctif |
| --- | --- | --- |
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
