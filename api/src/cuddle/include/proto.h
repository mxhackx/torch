/**
 * @file
 * @brief Prototypes du module cuddle : un dataframe en colonnes typées, branché sur tensor.
 */
#ifndef CUDDLE_PROTO_H
    #define CUDDLE_PROTO_H
    #include "struct.h"

/* Les fonctions qui rendent un pointeur rendent NULL en cas d'erreur, celles qui
 * rendent un bool rendent false. last_error() (module error) donne la cause. Un dataframe rendu est
 * nouveau et appartient à l'appelant (df_free) : les entrées ne sont jamais modifiées. */

/* Création et informations */
/* Lit un CSV avec en-tête : types déduits (bool, int, float, string), vide = manquant */
API dataframe_t *df_read_csv(const char *path, char sep);
/* Écrit un CSV avec en-tête */
API bool df_write_csv(const dataframe_t *df, const char *path, char sep);
/* Libère le dataframe */
API void df_free(dataframe_t *df);
/* Indice d'une colonne, ou -1 si elle n'existe pas (last_error) */
API int df_column_index(const dataframe_t *df, const char *name);
/* Valeurs d'une colonne numérique ou booléenne : le tenseur appartient au dataframe */
API const tensor_t *df_column_tensor(const dataframe_t *df, const char *name);
/* Copie indépendante */
API dataframe_t *df_copy(const dataframe_t *df);

/* Accès à une cellule */
API bool df_get_int(const dataframe_t *df, size_t row, const char *column, int64_t *out);
API bool df_get_float(const dataframe_t *df, size_t row, const char *column, double *out);
/* Chaîne d'une cellule de texte (NULL si manquante ou en erreur) */
API const char *df_get_string(const dataframe_t *df, size_t row, const char *column);
/* Vrai si la cellule est manquante */
API bool df_is_null(const dataframe_t *df, size_t row, const char *column);

/* Lignes */
API dataframe_t *df_head(const dataframe_t *df, size_t n);
API dataframe_t *df_tail(const dataframe_t *df, size_t n);
/* Garde les lignes où le masque (tenseur bool de nrows éléments) est vrai */
API dataframe_t *df_filter(const dataframe_t *df, const tensor_t *mask);
/* Trie par une colonne (tri stable, valeurs manquantes à la fin) */
API dataframe_t *df_sort(const dataframe_t *df, const char *column, bool ascending);
/* Masque des lignes dont la colonne numérique ou booléenne vérifie la comparaison */
API tensor_t *df_where_num(const dataframe_t *df, const char *column, cmp_op_t op, double value);
/* Masque des lignes dont la colonne de texte vérifie la comparaison (=, != ou ordre) */
API tensor_t *df_where_str(const dataframe_t *df, const char *column, cmp_op_t op, const char *value);
/* Combinaison de masques de même taille */
API tensor_t *df_mask_and(const tensor_t *a, const tensor_t *b);
API tensor_t *df_mask_or(const tensor_t *a, const tensor_t *b);
API tensor_t *df_mask_not(const tensor_t *a);

/* Colonnes */
API dataframe_t *df_select(const dataframe_t *df, const char *const *names, size_t n);
API dataframe_t *df_drop(const dataframe_t *df, const char *const *names, size_t n);
/* Ajoute ou remplace une colonne depuis un tenseur 1D de nrows éléments : la colonne prend son dtype */
API dataframe_t *df_with_column(const dataframe_t *df, const char *name, const tensor_t *values);
/* Change le type d'une colonne : n'importe quel dtype de torch, ou COL_STRING */
API dataframe_t *df_astype(const dataframe_t *df, const char *column, col_type_t type);
/* Applique f à chaque valeur d'une colonne numérique (les manquantes restent manquantes) */
API dataframe_t *df_apply(const dataframe_t *df, const char *column, double (*f)(double));

/* Valeurs manquantes */
API dataframe_t *df_dropna(const dataframe_t *df);
API dataframe_t *df_fillna_num(const dataframe_t *df, const char *column, double value);
API dataframe_t *df_fillna_str(const dataframe_t *df, const char *column, const char *value);

/* Analyse */
/* Regroupe par la colonne key et agrège les colonnes numériques values (n colonnes) */
API dataframe_t *df_groupby(const dataframe_t *df, const char *key, const char *const *values,
                        size_t n, agg_kind_t agg);
/* Valeurs distinctes d'une colonne, dans l'ordre de première apparition */
API dataframe_t *df_unique(const dataframe_t *df, const char *column);
/* Effectif de chaque valeur, du plus fréquent au moins fréquent */
API dataframe_t *df_value_counts(const dataframe_t *df, const char *column);
/* Statistiques (count, mean, std, min, 25%, 50%, 75%, max) de chaque colonne numérique */
API dataframe_t *df_describe(const dataframe_t *df);
/* Matrice de corrélation de Pearson des colonnes numériques */
API dataframe_t *df_corr(const dataframe_t *df);
/* Affiche les types et les effectifs de valeurs manquantes */
API void df_info(const dataframe_t *df);
/* Affiche les n premières lignes sous forme de tableau */
API void df_print(const dataframe_t *df, size_t n);

/* Pont avec tensor */
/* Matrice (lignes, n) du dtype voulu des colonnes nommées ; n = 0 : toutes les colonnes numériques.
 * Une valeur manquante devient NaN : elle n'est possible que pour un dtype flottant. */
API tensor_t *df_to_tensor(const dataframe_t *df, const char *const *names, size_t n, dtype_t dtype);
/* Dataframe depuis un tenseur 1D ou 2D : les colonnes gardent son dtype ; names donne une colonne par colonne du tenseur (NULL : c0, c1...) */
API dataframe_t *df_from_tensor(const tensor_t *t, const char *const *names);
/* Sépare les caractéristiques X (toutes les colonnes numériques sauf target) et la cible y, chacune du dtype voulu */
API bool df_split_xy(const dataframe_t *df, const char *target, tensor_t **x, dtype_t x_dtype,
                 tensor_t **y, dtype_t y_dtype);

/* Internes */
char *df_strdup(const char *s);
int text_casecmp(const char *a, const char *b);
size_t csv_split_line(char *line, char sep, char **fields, size_t max);
bool cell_is_null(const char *s);
bool cell_is_bool(const char *s);
bool cell_is_int(const char *s);
bool cell_is_float(const char *s);
col_type_t csv_infer_type(char *const *cells, size_t n);
bool column_init(column_t *c, const char *name, col_type_t type, size_t n);
void column_free(column_t *c);
bool column_set_null(column_t *c, size_t row, size_t nrows);
bool column_is_null(const column_t *c, size_t row);
bool column_copy_cell(column_t *dst, size_t i, const column_t *src, size_t j, size_t nrows);
dataframe_t *df_alloc(size_t ncols, size_t nrows);
dataframe_t *df_gather(const dataframe_t *df, const size_t *idx, size_t n);
column_t *df_find(const dataframe_t *df, const char *name);
double column_number(const column_t *c, size_t row);
void *column_data(const column_t *c);
int64_t column_int(const column_t *c, size_t row);
bool column_set_int(column_t *c, size_t row, int64_t value);
bool column_is_float(const column_t *c);
bool type_is_float(col_type_t type);
const char *column_type_name(col_type_t type);
void column_format(const column_t *c, size_t row, char *buf, size_t size, bool full);
bool is_numeric(const column_t *c);
size_t *sort_indices(const column_t *c, size_t n, bool asc);
size_t run_end(const column_t *c, const size_t *idx, size_t from, size_t n);
double agg_run(const column_t *c, const size_t *idx, size_t from, size_t to, agg_kind_t agg, bool *present);
bool column_missing(const column_t *c, size_t row);
bool column_set_number(column_t *c, size_t row, double value);
int column_compare(const column_t *c, size_t i, size_t j);

#endif
