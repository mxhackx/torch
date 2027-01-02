/**
 * @file
 * @brief Sélection et ajout de colonnes.
 */
#include "main.h"

/**
 * @brief Copie une colonne dans la colonne dst du dataframe out.
 * @param out Le dataframe de destination.
 * @param dst Indice de la colonne de destination.
 * @param src La colonne source.
 * @return true en cas de succès, false sinon (df_error).
 */
static bool copy_column(dataframe_t *out, size_t dst, const column_t *src)
{
    column_t *d = &out->cols[dst];

    if (!column_init(d, src->name, src->type, out->nrows))
        return false;
    for (size_t r = 0; r < out->nrows; r++)
        if (!column_copy_cell(d, r, src, r, out->nrows))
            return false;
    return true;
}

/**
 * @brief Garde les colonnes listées, dans cet ordre.
 * @param df Le dataframe.
 * @param names Noms des colonnes.
 * @param n Leur nombre.
 * @return Le nouveau dataframe, ou NULL (df_error).
 */
dataframe_t *df_select(const dataframe_t *df, const char *const *names, size_t n)
{
    dataframe_t *out = df && names ? df_alloc(n, df->nrows) : NULL;

    if (!df || !names)
        set_error("df_select: the dataframe and the names must not be NULL");
    for (size_t i = 0; out && i < n; i++){
        column_t *c = df_find(df, names[i]);

        if (!c || !copy_column(out, i, c)){
            df_free(out);
            return NULL;
        }
    }
    return out;
}

/**
 * @brief Retire les colonnes listées.
 * @param df Le dataframe.
 * @param names Noms des colonnes à retirer (elles doivent exister).
 * @param n Leur nombre.
 * @return Le nouveau dataframe, ou NULL (df_error).
 */
dataframe_t *df_drop(const dataframe_t *df, const char *const *names, size_t n)
{
    const char **keep = df && names ? malloc((df->ncols + 1) * sizeof(char *)) : NULL;
    size_t k = 0;
    dataframe_t *out = NULL;
    bool ok = keep != NULL;

    for (size_t i = 0; ok && i < n; i++)
        ok = df_find(df, names[i]) != NULL;
    for (size_t c = 0; ok && c < df->ncols; c++){
        bool dropped = false;

        for (size_t i = 0; i < n; i++)
            dropped = dropped || strcmp(names[i], df->cols[c].name) == 0;
        if (!dropped)
            keep[k++] = df->cols[c].name;
    }
    if (!keep)
        set_error("df_drop: the dataframe and the names must not be NULL");
    out = ok ? df_select(df, keep, k) : NULL;
    free(keep);
    return out;
}

/**
 * @brief Remplit une colonne depuis un tenseur du type voulu.
 * @param c La colonne initialisée.
 * @param t Le tenseur (converti en float64 ou int64).
 * @param n Nombre de lignes.
 * @return true en cas de succès, false sinon (df_error).
 */
static bool fill_from_tensor(column_t *c, const tensor_t *t, size_t n)
{
    tensor_t *flat = tensor_is_contiguous(t) ? NULL : tensor_contiguous(t);
    const tensor_t *src = flat ? flat : t;

    if (!src){
        set_error("df_with_column: cannot read the tensor");
        return false;
    }
    memcpy(column_data(c), tensor_const_data(src), n * tensor_itemsize(src));
    tensor_release(flat);
    return true;
}

/**
 * @brief Ajoute une colonne (ou remplace celle du même nom) depuis un tenseur 1D.
 * @param df Le dataframe.
 * @param name Le nom de la colonne.
 * @param values Tenseur 1D de nrows éléments, de n'importe quel dtype : la colonne le garde.
 * @return Le nouveau dataframe, ou NULL (df_error).
 * @note Une valeur NaN d'un tenseur flottant devient une valeur manquante.
 */
dataframe_t *df_with_column(const dataframe_t *df, const char *name, const tensor_t *values)
{
    col_type_t type = values ? (col_type_t)tensor_dtype(values) : DT_FLOAT64;
    column_t *old = df && name ? df_find(df, name) : NULL;
    size_t slot = old ? (size_t)(old - df->cols) : df ? df->ncols : 0;
    dataframe_t *out = NULL;
    column_t *c;

    if (!df || !name || !values || tensor_ndim(values) != 1 || tensor_numel(values) != df->nrows
        || df->nrows == 0){
        set_error("df_with_column: need a 1D tensor with one value per row (%zu, at least 1)",
                 df ? df->nrows : (size_t)0);
        return NULL;
    }
    out = df_alloc(old ? df->ncols : df->ncols + 1, df->nrows);
    for (size_t i = 0; out && i < out->ncols; i++)
        if (i != slot && !copy_column(out, i, &df->cols[i])){
            df_free(out);
            return NULL;
        }
    c = out ? &out->cols[slot] : NULL;
    if (!c || !column_init(c, name, type, df->nrows) || !fill_from_tensor(c, values, df->nrows)){
        df_free(out);
        return NULL;
    }
    for (size_t r = 0; column_is_float(c) && r < df->nrows; r++)
        if (isnan(column_number(c, r)) && !column_set_null(c, r, df->nrows)){
            df_free(out);
            return NULL;
        }
    return out;
}
