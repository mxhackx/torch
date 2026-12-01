# Problèmes connus

Afficher dans le terminal : `make issues` (à la racine).
Dernière vérification : 2026-12-01.

## Ouverts

| N° | Gravité | Erreur | Lignes | Correctifs possibles | Tests |
| --- | --- | --- | --- | --- | --- |
| 1 | Bloquant | Le projet ne compile pas : prototype de `tensor_get` différent de sa définition | [proto.h:54](api/src/tensor/include/proto.h#L54), [get.c:3](api/src/tensor/get.c#L3) | Ajouter `size_t indices_len` au prototype | Aucun test ne peut être lancé tant que le projet ne compile pas |
| 2 | Crash | Division par zéro quand une dimension vaut 1 | [valid.c:21](api/src/tensor/valid.c#L21), [valid.c:29](api/src/tensor/valid.c#L29), [valid.c:43](api/src/tensor/valid.c#L43) | Ligne 21 : `if (tensor->strides[i] == 0 \|\| dim == 1)` | 7 échecs : `tensor_get::single_element_1d`, `tensor_get::size_one_first_dim`, `tensor_get::size_one_last_dim`, `tensor_get::all_dims_of_size_one`, `tensor_get::offset_on_last_element`, `tensor_get::huge_offset`, `tensor_is_valid::size_one_dimension` |
| 3 | Bug | `tensor_new` accepte une dimension supérieure à `INT64_MAX` dans un tenseur vide, que `tensor_is_valid` refuse | [tensor.c:31](api/src/tensor/tensor.c#L31) | Dans la boucle : `if (shape[i] > INT64_MAX) return (-1);` | 1 échec : `tensor_new::result_is_always_valid` |
| 4 | Conception | `strides` est non signé : strides négatifs impossibles, branche jamais exécutée | [struct.h:28](api/src/tensor/include/struct.h#L28), [valid.c:39](api/src/tensor/valid.c#L39) | Passer `strides` en `int64_t`, ou supprimer la branche | Aucun : cas impossible à écrire avec un type non signé |
| 5 | Conception | Les données d'un nouveau tenseur ne sont pas initialisées | [tensor.c:66](api/src/tensor/tensor.c#L66) | Appeler `storage_zero` après `storage_new`, ou le documenter comme voulu | Aucun : comportement à décider |
| 6 | Mineur | Un compteur de références saturé est quand même décrémenté | [storage.c:28](api/src/storage/storage.c#L28), [storage.c:49](api/src/storage/storage.c#L49) | Dans `storage_release`, ignorer `SIZE_MAX` | Aucun : `storage::retain_saturates` ne teste que `storage_retain` |
| 7 | Mineur | Avertissements : comparaisons signé et non signé | [get.c:36](api/src/tensor/get.c#L36), [get.c:38](api/src/tensor/get.c#L38) | `size_t i` pour la boucle ; convertir `shape[i]` en `int64_t` | Aucun : visible à la compilation (`make`) |
| 8 | Mineur | Avertissement : variable `data` inutilisée | [info.c:39](api/src/tensor/info.c#L39) | Supprimer la déclaration | Aucun : visible à la compilation (`make`) |

## Résolus

| N° | Erreur | Correctif |
| --- | --- | --- |
| - | `storage_data` : header et définition différents | Prototypes alignés dans `storage/include/proto.h` |

## Tenir ce fichier à jour

- Un problème par ligne, dans les mêmes colonnes. Écrire `\|` pour une barre
  verticale.
- Colonne « Tests » : les tests qui échouent à cause du problème, ou pourquoi
  il n'y en a pas.
- Quand un problème est corrigé, déplacer sa ligne dans « Résolus » sans
  réutiliser son numéro.
- Si le code bouge, corriger les numéros de lignes.
