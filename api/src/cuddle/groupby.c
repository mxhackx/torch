/**
 * @file
 * @brief Regroupement par une colonne et agrégation.
 */
#include "main.h"

/**
 * @brief Compte les lignes dont la clé n'est pas manquante (elles sont triées en premier).
 * @param k La colonne clé.
 * @param idx Les indices triés.
 * @param n Nombre de lignes.
 * @return Le nombre de lignes à clé présente.
 */
static size_t present_rows(const column_t *k, const size_t *idx, size_t n)
{
    size_t m = 0;

    while (m < n && !column_missing(k, idx[m]))
        m++;
    return m;
}

/**
 * @brief Nombre de groupes parmi les m premières lignes triées.
 * @param k La colonne clé.
 * @param idx Les indices triés.
 * @param m Nombre de lignes à clé présente.
 * @return Le nombre de groupes.
 */
static size_t count_groups(const column_t *k, const size_t *idx, size_t m)
{
    size_t groups = 0;

    for (size_t i = 0; i < m; i = run_end(k, idx, i, m))
        groups++;
    return groups;
}

/**
 * @brief Remplit les colonnes du résultat, un groupe par ligne.
 * @param out Le résultat (colonnes initialisées).
 * @param df Le dataframe d'entrée.
 * @param cols Colonnes à agréger.
 * @param idx Indices triés par clé.
 * @param m Nombre de lignes à clé présente.
 * @param agg L'agrégation.
 * @return true en cas de succès, false sinon (df_error).
 */
static bool fill_groups(dataframe_t *out, const column_t *key, const column_t *const *cols,
                        const size_t *idx, size_t m, agg_kind_t agg)
{
    size_t g = 0;
    bool present;
    double v;

    for (size_t i = 0, end; i < m; i = end, g++){
        end = run_end(key, idx, i, m);
        if (!column_copy_cell(&out->cols[0], g, key, idx[i], out->nrows))
            return false;
        for (size_t c = 0; cols[c]; c++){
            v = agg_run(cols[c], idx, i, end, agg, &present);
            if (!present && !column_set_null(&out->cols[c + 1], g, out->nrows))
                return false;
            if (present)
                column_set_number(&out->cols[c + 1], g, v);
        }
    }
    return true;
}

/**
 * @brief Crée le résultat : la clé, puis une colonne par colonne agrégée.
 * @param key La colonne clé.
 * @param cols Colonnes à agréger (terminé par NULL).
 * @param groups Nombre de groupes.
 * @param agg L'agrégation.
 * @return Le dataframe, ou NULL (df_error).
 */
static dataframe_t *make_result(const column_t *key, const column_t *const *cols, size_t groups,
                                agg_kind_t agg)
{
    size_t n = 0;
    dataframe_t *out;

    while (cols[n])
        n++;
    out = df_alloc(n + 1, groups);
    if (out && !column_init(&out->cols[0], key->name, key->type, groups)){
        df_free(out);
        return NULL;
    }
    for (size_t c = 0; out && c < n; c++)
        if (!column_init(&out->cols[c + 1], cols[c]->name,
                         agg == AGG_COUNT ? DT_INT64 : DT_FLOAT64, groups)){
            df_free(out);
            return NULL;
        }
    return out;
}

/**
 * @brief Regroupe les lignes par la valeur d'une colonne et agrège des colonnes numériques.
 * @param df Le dataframe.
 * @param key La colonne de regroupement (tout type).
 * @param values Les colonnes à agréger (numériques ou booléennes).
 * @param n Leur nombre.
 * @param agg L'agrégation (somme, moyenne, min, max, effectif).
 * @return Un dataframe d'une ligne par groupe, trié par clé : la clé puis les colonnes agrégées
 * (flottantes, entières pour AGG_COUNT), ou NULL (df_error).
 * @note Les lignes dont la clé est manquante sont ignorées. Les valeurs manquantes ne comptent pas.
 */
dataframe_t *df_groupby(const dataframe_t *df, const char *key, const char *const *values,
                        size_t n, agg_kind_t agg)
{
    column_t *k = df_find(df, key);
    const column_t **cols = k && values ? calloc(n + 1, sizeof(*cols)) : NULL;
    size_t *idx = NULL;
    size_t m;
    dataframe_t *out = NULL;

    if (k && !values)
        set_error("df_groupby: the list of columns to aggregate must not be NULL");
    for (size_t i = 0; cols && i < n; i++){
        cols[i] = df_find(df, values[i]);
        if (!cols[i] || cols[i]->type == COL_STRING){
            set_error("df_groupby: column '%s' is missing or is a text column", values[i]);
            free(cols);
            return NULL;
        }
    }
    idx = cols ? sort_indices(k, df->nrows, true) : NULL;
    m = idx ? present_rows(k, idx, df->nrows) : 0;
    out = idx ? make_result(k, cols, count_groups(k, idx, m), agg) : NULL;
    if (out && !fill_groups(out, k, cols, idx, m, agg)){
        df_free(out);
        out = NULL;
    }
    free(idx);
    free(cols);
    return out;
}
