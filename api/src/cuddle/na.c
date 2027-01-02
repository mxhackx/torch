/**
 * @file
 * @brief Valeurs manquantes : suppression des lignes et remplissage.
 */
#include "main.h"

/**
 * @brief Supprime les lignes qui ont au moins une valeur manquante.
 * @param df Le dataframe.
 * @return Le nouveau dataframe, ou NULL (df_error).
 */
dataframe_t *df_dropna(const dataframe_t *df)
{
    size_t *idx = df ? malloc((df->nrows + 1) * sizeof(size_t)) : NULL;
    size_t n = 0;
    bool missing;
    dataframe_t *out;

    if (!idx){
        set_error("df_dropna: the dataframe must not be NULL (or out of memory)");
        return NULL;
    }
    for (size_t r = 0; r < df->nrows; r++){
        missing = false;
        for (size_t c = 0; c < df->ncols; c++)
            missing = missing || column_missing(&df->cols[c], r);
        if (!missing)
            idx[n++] = r;
    }
    out = df_gather(df, idx, n);
    free(idx);
    return out;
}

/**
 * @brief Remplace les valeurs manquantes d'une colonne numérique.
 * @param df Le dataframe.
 * @param column La colonne (numérique ou booléenne).
 * @param value La valeur de remplacement.
 * @return Le nouveau dataframe, ou NULL (df_error).
 */
dataframe_t *df_fillna_num(const dataframe_t *df, const char *column, double value)
{
    column_t *c = df_find(df, column);
    dataframe_t *out = NULL;
    column_t *d;

    if (c && c->type == COL_STRING){
        set_error("df_fillna_num: column '%s' is a text column, use df_fillna_str", column);
        return NULL;
    }
    out = c ? df_copy(df) : NULL;
    d = out ? &out->cols[c - df->cols] : NULL;
    for (size_t r = 0; d && d->valid && r < df->nrows; r++)
        if (!d->valid[r])
            column_set_number(d, r, value);
    if (d){
        free(d->valid);
        d->valid = NULL;
    }
    return out;
}

/**
 * @brief Remplace les valeurs manquantes d'une colonne de texte.
 * @param df Le dataframe.
 * @param column La colonne de texte.
 * @param value Le texte de remplacement.
 * @return Le nouveau dataframe, ou NULL (df_error).
 */
dataframe_t *df_fillna_str(const dataframe_t *df, const char *column, const char *value)
{
    column_t *c = df_find(df, column);
    dataframe_t *out = NULL;
    column_t *d;

    if (c && (c->type != COL_STRING || !value)){
        set_error("df_fillna_str: column '%s' is not a text column (or value is NULL)", column);
        return NULL;
    }
    out = c ? df_copy(df) : NULL;
    d = out ? &out->cols[c - df->cols] : NULL;
    for (size_t r = 0; d && r < df->nrows; r++)
        if (!d->strings[r] && !(d->strings[r] = df_strdup(value))){
            set_error("df_fillna_str: out of memory");
            df_free(out);
            return NULL;
        }
    if (d){
        free(d->valid);
        d->valid = NULL;
    }
    return out;
}
