/**
 * @file
 * @brief Sélection de lignes : head, tail et filtre par masque.
 */
#include "main.h"

/**
 * @brief Garde les lignes first..first + n - 1.
 * @param df Le dataframe.
 * @param first Première ligne.
 * @param n Nombre de lignes (déjà borné).
 * @return Le nouveau dataframe, ou NULL.
 */
static dataframe_t *range(const dataframe_t *df, size_t first, size_t n)
{
    size_t *idx = malloc((n + 1) * sizeof(size_t));
    dataframe_t *out;

    if (!idx){
        set_error("df_head/df_tail: out of memory selecting %zu rows", n);
        return NULL;
    }
    for (size_t i = 0; i < n; i++)
        idx[i] = first + i;
    out = df_gather(df, idx, n);
    free(idx);
    return out;
}

/**
 * @brief Les n premières lignes (ou toutes s'il y en a moins).
 * @param df Le dataframe.
 * @param n Nombre de lignes.
 * @return Le nouveau dataframe, ou NULL (df_error).
 */
dataframe_t *df_head(const dataframe_t *df, size_t n)
{
    if (!df){
        set_error("df_head: the dataframe must not be NULL");
        return NULL;
    }
    return range(df, 0, n < df->nrows ? n : df->nrows);
}

/**
 * @brief Les n dernières lignes (ou toutes s'il y en a moins).
 * @param df Le dataframe.
 * @param n Nombre de lignes.
 * @return Le nouveau dataframe, ou NULL (df_error).
 */
dataframe_t *df_tail(const dataframe_t *df, size_t n)
{
    if (!df){
        set_error("df_tail: the dataframe must not be NULL");
        return NULL;
    }
    n = n < df->nrows ? n : df->nrows;
    return range(df, df->nrows - n, n);
}

/**
 * @brief Garde les lignes où le masque est vrai.
 * @param df Le dataframe.
 * @param mask Tenseur DT_BOOL 1D de nrows éléments (voir df_where_num, df_mask_and...).
 * @return Le nouveau dataframe, ou NULL (df_error).
 */
dataframe_t *df_filter(const dataframe_t *df, const tensor_t *mask)
{
    const uint8_t *m;
    size_t *idx;
    size_t n = 0;
    dataframe_t *out;

    if (!df || !mask || tensor_dtype(mask) != DT_BOOL || tensor_ndim(mask) != 1
        || tensor_numel(mask) != df->nrows){
        set_error("df_filter: the mask must be a 1D bool tensor with one value per row (%zu)",
                 df ? df->nrows : (size_t)0);
        return NULL;
    }
    idx = malloc((df->nrows + 1) * sizeof(size_t));
    m = df->nrows ? tensor_const_data(mask) : NULL;
    if (!idx){
        set_error("df_filter: out of memory");
        return NULL;
    }
    for (size_t r = 0; r < df->nrows; r++)
        if (m[r])
            idx[n++] = r;
    out = df_gather(df, idx, n);
    free(idx);
    return out;
}
