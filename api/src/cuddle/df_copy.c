/**
 * @file
 * @brief Copie d'un dataframe, entière ou par une liste de lignes.
 */
#include "main.h"

/**
 * @brief Construit un dataframe avec les lignes idx (dans cet ordre) de df.
 * @param df Le dataframe source.
 * @param idx Indices des lignes à garder (un même indice peut se répéter).
 * @param n Nombre d'indices.
 * @return Le nouveau dataframe, ou NULL (df_error).
 */
dataframe_t *df_gather(const dataframe_t *df, const size_t *idx, size_t n)
{
    dataframe_t *out = df_alloc(df->ncols, n);

    for (size_t c = 0; out && c < df->ncols; c++)
        if (!column_init(&out->cols[c], df->cols[c].name, df->cols[c].type, n)){
            df_free(out);
            return NULL;
        }
    for (size_t c = 0; out && c < df->ncols; c++)
        for (size_t r = 0; r < n; r++)
            if (!column_copy_cell(&out->cols[c], r, &df->cols[c], idx[r], n)){
                df_free(out);
                return NULL;
            }
    return out;
}

/**
 * @brief Copie indépendante d'un dataframe.
 * @param df Le dataframe.
 * @return La copie, ou NULL (df_error).
 */
dataframe_t *df_copy(const dataframe_t *df)
{
    size_t *idx;
    dataframe_t *out;

    if (!df){
        set_error("df_copy: the dataframe must not be NULL");
        return NULL;
    }
    idx = malloc((df->nrows + 1) * sizeof(size_t));
    if (!idx){
        set_error("df_copy: out of memory");
        return NULL;
    }
    for (size_t r = 0; r < df->nrows; r++)
        idx[r] = r;
    out = df_gather(df, idx, df->nrows);
    free(idx);
    return out;
}
