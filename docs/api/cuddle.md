---
title: cuddle, un dataframe en C branché sur libfrost : CSV, filtres, groupby et tenseurs
description: Lire un CSV, filtrer, trier, grouper et décrire des données tabulaires en C avec cuddle, puis passer les colonnes à libfrost sous forme de tenseurs pour entraîner un modèle.
---
# cuddle : des tables de données en C

Le module `cuddle` est un dataframe à la pandas. Chaque colonne numérique est un
`tensor_t` 1D contigu : on passe donc des données tabulaires aux statistiques, à
l'autograd et aux modèles sans copie intermédiaire ni conversion.

```c
#include "src/cuddle/include/main.h"

dataframe_t *df = df_read_csv("data.csv", ',');
dataframe_t *ok = df_dropna(df);
tensor_t *mask = df_where_num(ok, "age", DF_GT, 18);
dataframe_t *adults = df_filter(ok, mask);

tensor_t *x;
tensor_t *y;
df_split_xy(adults, "score", &x, DT_FLOAT64, &y, DT_FLOAT64);  /* X (n, k), y (n) */
/* ... autograd, optimiseurs, modèles ... */
```

Compilation (depuis la racine du dépôt, une fois `make -C api` terminé) :

```sh
gcc -std=c11 -Iapi/include -Iapi demo.c -Lapi -lfrost -lm -Wl,-rpath,$PWD/api -o demo
```

Un exemple complet est dans `examples/cuddle_train.c` : il lit un CSV, retire les lignes
incomplètes, ajoute une colonne de biais et entraîne une régression linéaire avec
l'autograd (il retrouve les coefficients 3, -2 et 1).

## Types

Le type d'une colonne est un `dtype_t` du module `tensor` (`DT_BOOL`, `DT_UINT8`, `DT_INT32`,
`DT_INT64`, `DT_FLOAT32`, `DT_FLOAT64`), ou `COL_STRING` pour du texte. La liste vient de
`tensor/include/dtype_list.def` : un dtype ajouté là-bas est disponible dans `cuddle` sans rien
changer. La lecture d'un CSV choisit `bool`, `int64`, `float64` ou texte ; `df_astype`
convertit vers n'importe quel autre type.

```c
dataframe_t *small = df_astype(df, "age", DT_INT32);
tensor_t *x = df_to_tensor(df, names, 2, DT_FLOAT32);   /* pour un réseau */
```

## Fonctions

| Fonction | Rôle |
| --- | --- |
| `df_read_csv(path, sep)`, `df_write_csv(df, path, sep)` | Lire et écrire un CSV avec en-tête (types déduits, guillemets, vide = manquant) |
| `df_free`, `df_copy`, `df_column_index`, `df_column_tensor` | Vie d'un dataframe et accès à ses colonnes |
| `df_get_int`, `df_get_float`, `df_get_string`, `df_is_null` | Lire une cellule |
| `df_head`, `df_tail`, `df_filter`, `df_sort` | Lignes : début, fin, filtre par masque, tri stable (manquants à la fin) |
| `df_where_num`, `df_where_str`, `df_mask_and`, `df_mask_or`, `df_mask_not` | Masques booléens de lignes |
| `df_select`, `df_drop`, `df_with_column`, `df_astype`, `df_apply` | Colonnes |
| `df_dropna`, `df_fillna_num`, `df_fillna_str` | Valeurs manquantes |
| `df_groupby`, `df_unique`, `df_value_counts` | Groupes et valeurs distinctes |
| `df_describe`, `df_corr`, `df_info`, `df_print` | Statistiques (ddof = 1 comme pandas), corrélation de Pearson, affichage |
| `df_to_tensor`, `df_from_tensor`, `df_split_xy` | Pont avec les tenseurs |

Règles communes :

- Toute fonction qui rend un dataframe en rend un **nouveau**, à libérer avec `df_free` : les
  entrées ne sont jamais modifiées.
- Une fonction qui rend un pointeur rend `NULL` en cas d'erreur, une fonction qui rend un
  `bool` rend `false`. La cause est dans `last_error()` (module `error`).
- Une valeur manquante est marquée par un masque de validité ; dans un flottant c'est un
  `NaN`. Un tenseur entier ne peut pas contenir de manquant : `df_to_tensor` refuse (utilisez
  `df_dropna` ou `df_fillna_num` d'abord).
- Les comparaisons des filtres (`DF_EQ`, `DF_NE`, `DF_LT`, `DF_LE`, `DF_GT`, `DF_GE`) sont
  listées dans `cmp_list.def`. Les agrégations du groupby sont `AGG_SUM`, `AGG_MEAN`,
  `AGG_MIN`, `AGG_MAX` et `AGG_COUNT`.

## Erreurs

Tous les messages ont la forme `fonction: cause`. Les principaux :

| Message | Cause |
| --- | --- |
| `df_read_csv: cannot open '...'` | fichier introuvable ou illisible |
| `df_read_csv: line N has a different number of fields than the header (M)` | ligne de CSV mal formée |
| `df_find: column '...' not found` | nom de colonne inexistant |
| `df_filter: the mask must be a 1D bool tensor with one value per row (N)` | masque invalide |
| `df_where_num: column '...' is a text column, use df_where_str` | mauvais type de colonne |
| `df_to_tensor: missing values cannot be stored in a ... tensor (...)` | manquants dans un tenseur entier |
| `df_groupby: column '...' is missing or is a text column` | colonne à agréger invalide |
| `df_split_xy: target '...' must be numeric and x, y must not be NULL` | cible non numérique |
| `out of memory` (avec le nom de la fonction) | allocation impossible |

## Vitesse

Mesurée sur 1 000 000 de lignes et 3 colonnes (`bench/cuddle/bench.c`, compilé en `-O2`) :

| Opération | Temps |
| --- | --- |
| `df_read_csv` (avec déduction des types) | environ 440 ms |
| `df_where_num` + `df_filter` | environ 55 ms |
| `df_sort` sur flottants / sur texte | environ 320 ms / 300 ms |
| `df_groupby` (moyenne, 100 groupes) | environ 275 ms |
| `df_describe` | environ 95 ms |
| `df_to_tensor` | environ 14 ms |

À titre de comparaison, `csv.reader` de Python seul lit le même fichier en 630 ms, sans
déduire les types.

## À savoir

- `cuddle` n'a ni index, ni dates, ni jointures (`merge`), ni `pivot`.
- Les fonctions `df_*` publiques sont exportées par `libfrost.so` ; les fonctions internes
  (`column_*`, `csv_*`...) restent cachées.
