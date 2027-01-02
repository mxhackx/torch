/**
 * @file
 * @brief Valeurs distinctes d'une colonne et effectifs.
 */
#include "main.h"

/**
 * @brief Compare deux groupes par première apparition.
 * @param a Premier groupe (première ligne, effectif).
 * @param b Second groupe.
 * @return Négatif, nul ou positif.
 */
static int by_first(const void *a, const void *b)
{
    const size_t *x = a;
    const size_t *y = b;

    return x[0] < y[0] ? -1 : x[0] > y[0];
}

/**
 * @brief Compare deux groupes par effectif décroissant, puis par première apparition.
 * @param a Premier groupe.
 * @param b Second groupe.
 * @return Négatif, nul ou positif.
 */
static int by_count(const void *a, const void *b)
{
    const size_t *x = a;
    const size_t *y = b;

    if (x[1] != y[1])
        return x[1] < y[1] ? 1 : -1;
    return by_first(a, b);
}

/**
 * @brief Liste les groupes de valeurs égales, valeurs manquantes exclues.
 * @param c La colonne.
 * @param n Nombre de lignes.
 * @param groups Reçoit le nombre de groupes.
 * @param cmp Ordre final des groupes (by_first ou by_count).
 * @return Un tableau de paires (première ligne, effectif), à libérer, ou NULL (df_error).
 */
static size_t *find_groups(const column_t *c, size_t n, size_t *groups,
                           int (*cmp)(const void *, const void *))
{
    size_t *idx = sort_indices(c, n, true);
    size_t *pairs = idx ? malloc(2 * (n + 1) * sizeof(size_t)) : NULL;
    size_t end;

    *groups = 0;
    if (idx && !pairs)
        set_error("df_unique: out of memory");
    for (size_t i = 0; pairs && i < n && !column_missing(c, idx[i]); i = end){
        end = run_end(c, idx, i, n);
        pairs[2 * *groups] = idx[i];
        pairs[2 * *groups + 1] = end - i;
        (*groups)++;
    }
    free(idx);
    if (pairs)
        qsort(pairs, *groups, 2 * sizeof(size_t), cmp);
    return pairs;
}

/**
 * @brief Extrait les premières lignes des groupes dans un dataframe d'une colonne.
 * @param df Le dataframe.
 * @param column Le nom de la colonne.
 * @param pairs Les groupes.
 * @param groups Leur nombre.
 * @return Le dataframe d'une colonne, ou NULL (df_error).
 */
static dataframe_t *first_rows(const dataframe_t *df, const char *column, const size_t *pairs,
                               size_t groups)
{
    dataframe_t *one = df_select(df, &column, 1);
    size_t *rows = malloc((groups + 1) * sizeof(size_t));
    dataframe_t *out = NULL;

    if (!rows)
        set_error("df_unique: out of memory");
    for (size_t g = 0; rows && g < groups; g++)
        rows[g] = pairs[2 * g];
    if (rows && one)
        out = df_gather(one, rows, groups);
    free(rows);
    df_free(one);
    return out;
}

/**
 * @brief Valeurs distinctes d'une colonne, dans l'ordre de première apparition.
 * @param df Le dataframe.
 * @param column La colonne.
 * @return Un dataframe d'une colonne, ou NULL (df_error). Les valeurs manquantes sont exclues.
 */
dataframe_t *df_unique(const dataframe_t *df, const char *column)
{
    column_t *c = df_find(df, column);
    size_t groups;
    size_t *pairs = c ? find_groups(c, df->nrows, &groups, by_first) : NULL;
    dataframe_t *out = pairs ? first_rows(df, column, pairs, groups) : NULL;

    free(pairs);
    return out;
}

/**
 * @brief Effectif de chaque valeur d'une colonne, du plus fréquent au moins fréquent.
 * @param df Le dataframe.
 * @param column La colonne.
 * @return Un dataframe (la colonne, puis "count" en entiers), ou NULL (df_error).
 */
dataframe_t *df_value_counts(const dataframe_t *df, const char *column)
{
    column_t *c = df_find(df, column);
    size_t groups;
    size_t *pairs = c ? find_groups(c, df->nrows, &groups, by_count) : NULL;
    dataframe_t *keys = pairs ? first_rows(df, column, pairs, groups) : NULL;
    dataframe_t *out = keys ? df_alloc(2, groups) : NULL;

    if (out && (column_init(&out->cols[0], column, c->type, groups) == false
                || !column_init(&out->cols[1], "count", DT_INT64, groups))){
        df_free(out);
        out = NULL;
    }
    for (size_t g = 0; out && g < groups; g++){
        column_copy_cell(&out->cols[0], g, &keys->cols[0], g, groups);
        column_set_int(&out->cols[1], g, (int64_t)pairs[2 * g + 1]);
    }
    df_free(keys);
    free(pairs);
    return out;
}
