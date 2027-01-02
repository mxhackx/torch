---
title: Module cuddle de libfrost : conception d'un dataframe en colonnes typées
description: Conception du module cuddle de libfrost en C : colonnes portées par des tenseurs, types générés depuis dtype_list.def, valeurs manquantes, tri stable et découpage en fichiers.
---
# Module cuddle

## Rôle

`cuddle` manipule des données tabulaires (lire, filtrer, trier, grouper, décrire) et les
relie au reste de la bibliothèque : une colonne numérique **est** un tenseur.

## Choix

**Colonnes typées, stockées d'un bloc.** Une `column_t` porte un nom, un type, et soit un
`tensor_t` 1D contigu (colonnes numériques et booléennes), soit un tableau de `char *` (texte).
Le tenseur est utilisable tel quel par `tensor`, `stats`, `autograd` ou `loss`. Un dataframe
sans ligne n'a pas de tenseur.

**Types générés depuis `tensor/include/dtype_list.def`.** `col_type_t` est un `dtype_t`, plus
`COL_STRING` qui suit le dernier dtype. Tout l'accès générique (lire un nombre, écrire une
valeur, nommer un type) est écrit une fois avec une X-macro : ajouter un dtype à `tensor`
l'ajoute à `cuddle`. `cmp_list.def` génère de même les opérateurs de comparaison des filtres.

**Valeurs manquantes.** Un masque `valid` (1 octet par ligne, `NULL` si tout est présent)
marque les manquants ; dans une colonne flottante la valeur stockée est `NaN`. Les fonctions
de tri, de groupe et de statistiques l'ignorent ou le rangent à la fin selon leur sens, comme
pandas. Un manquant ne peut pas entrer dans un tenseur entier.

**Jamais de modification des entrées.** Chaque fonction qui transforme rend un dataframe
neuf. C'est plus coûteux en mémoire, mais sans effet de bord ni cas d'alias.

**Tri stable avec chemin rapide.** `df_sort` trie des indices par fusion (stable) ; pour une
colonne numérique sans manquant ni NaN et sans entier supérieur à 2^53, il trie des
`double` directement. `df_groupby` s'appuie sur ce tri : il regroupe les lignes de même clé,
puis agrège chaque plage (`run_end`, `agg_run`).

**Erreurs.** `cuddle` utilise `set_error` du module `error` : pas d'erreur propre au module.

**Portable en C11.** `strdup` et `strcasecmp` ne sont pas du C11 : `text.c` en fournit des
équivalents (`df_strdup`, `text_casecmp`).

## Fichiers

| Fichier | Contenu |
| --- | --- |
| `df_new.c`, `df_free.c` | `df_alloc` et `df_free`, chacune seule |
| `df_lookup.c` | `df_find`, `df_column_index`, `df_column_tensor` |
| `df_copy.c` | `df_gather` (lignes choisies) et `df_copy` |
| `column_new.c` | `column_init`, seule |
| `column.c` | libération, manquants (`column_set_null`, `column_is_null`) et copie d'une cellule |
| `column_read.c`, `column_write.c` | lire (`column_data`, `column_number`, `column_int`) et écrire (`column_set_number`, `column_set_int`) une valeur |
| `column_type.c` | noms et familles de types, `column_format` (tables générées par X-macro) |
| `column_compare.c` | `column_missing`, `column_compare` |
| `cell.c` | `df_get_int`, `df_get_float`, `df_get_string`, `df_is_null` |
| `csv_split.c`, `csv_infer.c`, `csv_read.c`, `csv_write.c` | découpe d'une ligne (guillemets), déduction des types, lecture, écriture |
| `rows.c`, `sort.c`, `mask.c` | début, fin, filtre ; tri stable ; masques de lignes |
| `select.c`, `cast.c`, `na.c` | colonnes, conversion de type, valeurs manquantes |
| `agg.c`, `groupby.c`, `unique.c`, `describe.c`, `corr.c`, `print.c` | analyse et affichage |
| `convert.c` | pont avec les tenseurs : `df_to_tensor`, `df_from_tensor`, `df_split_xy` |
| `text.c` | `df_strdup`, `text_casecmp` |
| `include/` | `main.h`, `struct.h`, `proto.h`, `cmp_list.def` |

Chaque fichier respecte la règle du projet : au plus 5 fonctions non statiques et 5 statiques.

## Tests

Six fichiers de tests couvrent le module (26 tests, comparés à NumPy pour `describe`, `corr`
et le tri) : `test_cuddle_csv.c`, `test_cuddle_access.c`, `test_cuddle_rows.c`,
`test_cuddle_columns.c`, `test_cuddle_analysis.c` et `test_cuddle_tensor.c`. Criterion lance
les tests en parallèle : chaque test écrit dans ses propres fichiers `/tmp`, nommés d'après son
suite et son nom.
