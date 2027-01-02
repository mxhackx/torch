/**
 * @file
 * @brief Pont avec torch : dataframe vers tenseur, tenseur vers dataframe.
 */
#include "main.h"

/**
 * @brief Liste les colonnes à convertir : celles nommées, ou toutes les numériques.
 * @param df Le dataframe.
 * @param names Les noms (ou NULL).
 * @param n Leur nombre (0 : toutes les colonnes numériques).
 * @param skip Colonne à exclure quand names est vide (peut être NULL).
 * @param count Reçoit le nombre de colonnes.
 * @return Un tableau de colonnes (à libérer), ou NULL (df_error).
 */
static const column_t **pick_columns(const dataframe_t *df, const char *const *names, size_t n,
                                     const column_t *skip, size_t *count)
{
    const column_t **cols = calloc(df->ncols + n + 1, sizeof(*cols));

    *count = 0;
    for (size_t i = 0; cols && i < n; i++){
        cols[i] = df_find(df, names[i]);
        if (!cols[i] || cols[i]->type == COL_STRING){
            set_error("df_to_tensor: column '%s' is missing or is a text column", names[i]);
            free(cols);
            return NULL;
        }
        (*count)++;
    }
    for (size_t c = 0; cols && n == 0 && c < df->ncols; c++)
        if (df->cols[c].type != COL_STRING && &df->cols[c] != skip)
            cols[(*count)++] = &df->cols[c];
    if (!cols)
        set_error("df_to_tensor: out of memory");
    return cols;
}

/**
 * @brief Remplit une matrice float64 avec les colonnes choisies (manquant = NaN).
 * @param df Le dataframe.
 * @param cols Les colonnes.
 * @param k Leur nombre.
 * @return Le tenseur float64 (lignes, k), ou NULL (df_error).
 */
static tensor_t *matrix_f64(const dataframe_t *df, const column_t *const *cols, size_t k)
{
    uint64_t shape[2] = {df->nrows, k};
    tensor_t *t = tensor_zeros(2, shape, DT_FLOAT64);

    for (size_t c = 0; t && c < k; c++)
        for (size_t r = 0; r < df->nrows; r++)
            ((double *)tensor_data(t))[r * k + c] = column_number(cols[c], r);
    if (!t)
        set_error("df_to_tensor: cannot allocate a (%zu, %zu) tensor", df->nrows, k);
    return t;
}

/**
 * @brief Convertit une matrice float64 vers un dtype, en refusant de perdre des manquants.
 * @param t La matrice float64 (consommée).
 * @param dtype Le dtype voulu.
 * @return Le tenseur converti (ou t si c'est déjà float64), ou NULL (df_error).
 */
static tensor_t *to_dtype(tensor_t *t, dtype_t dtype)
{
    const double *d = tensor_data(t);
    tensor_t *out;

    if (dtype == DT_FLOAT64 || !t)
        return t;
    for (size_t i = 0; !type_is_float(dtype) && i < tensor_numel(t); i++)
        if (isnan(d[i])){
            set_error("df_to_tensor: missing values cannot be stored in a %s tensor (use df_dropna or df_fillna_num first)",
                     column_type_name(dtype));
            tensor_release(t);
            return NULL;
        }
    out = tensor_cast(t, dtype);
    if (!out)
        set_error("df_to_tensor: cannot convert to %s", column_type_name(dtype));
    tensor_release(t);
    return out;
}

/**
 * @brief Matrice (lignes, colonnes) des colonnes choisies, du dtype voulu.
 * @param df Le dataframe.
 * @param names Noms des colonnes (ou NULL).
 * @param n Nombre de noms (0 : toutes les colonnes numériques).
 * @param dtype Le dtype du tenseur (DT_FLOAT64 pour un modèle, DT_FLOAT32 pour un réseau...).
 * @return Le tenseur (à libérer avec tensor_release), ou NULL (df_error). Une valeur manquante
 * devient NaN, ce qui n'est possible que pour un dtype flottant.
 */
tensor_t *df_to_tensor(const dataframe_t *df, const char *const *names, size_t n, dtype_t dtype)
{
    size_t k = 0;
    const column_t **cols = df && (names || n == 0) ? pick_columns(df, names, n, NULL, &k) : NULL;
    tensor_t *t = NULL;

    if (!df || (!names && n))
        set_error("df_to_tensor: the dataframe and the names must not be NULL");
    if (dtype < 0 || dtype >= DT_COUNT){
        set_error("df_to_tensor: invalid dtype %d", dtype);
        free(cols);
        return NULL;
    }
    if (cols && (k == 0 || df->nrows == 0))
        set_error("df_to_tensor: nothing to convert (%zu columns, %zu rows)", k, df->nrows);
    else if (cols)
        t = to_dtype(matrix_f64(df, cols, k), dtype);
    free(cols);
    return t;
}

/**
 * @brief Construit une colonne depuis la colonne j d'un tenseur contigu, sans changer de dtype.
 * @param c La colonne à initialiser.
 * @param name Son nom.
 * @param src Le tenseur vu comme une colonne (même dtype, contigu, rangé ligne par ligne).
 * @param dims Nombre de lignes et nombre de colonnes du tenseur.
 * @param j Colonne à lire.
 * @return true en cas de succès, false sinon (df_error).
 * @note Les entiers sont copiés sans passer par un double : int64 reste exact.
 */
static bool fill_from_matrix(column_t *c, const char *name, const column_t *src,
                             const size_t *dims, size_t j)
{
    size_t at;

    if (!column_init(c, name, src->type, dims[0]))
        return false;
    for (size_t r = 0; r < dims[0]; r++){
        at = r * dims[1] + j;
        if (column_is_float(src))
            column_set_number(c, r, column_number(src, at));
        else
            column_set_int(c, r, column_int(src, at));
        if (column_is_float(src) && isnan(column_number(src, at)) && !column_set_null(c, r, dims[0]))
            return false;
    }
    return true;
}

/**
 * @brief Dataframe depuis un tenseur 1D ou 2D.
 * @param t Le tenseur, de n'importe quel dtype : les colonnes le gardent, sans perte.
 * @param names Un nom par colonne (NULL : c0, c1...).
 * @return Le dataframe, ou NULL (df_error). NaN devient manquant.
 */
dataframe_t *df_from_tensor(const tensor_t *t, const char *const *names)
{
    bool ok = t && (tensor_ndim(t) == 1 || tensor_ndim(t) == 2) && tensor_numel(t) > 0;
    tensor_t *flat = ok ? tensor_contiguous(t) : NULL;
    size_t dims[2] = {ok ? tensor_shape(t)[0] : 0, ok && tensor_ndim(t) == 2 ? tensor_shape(t)[1] : 1};
    dataframe_t *df = flat ? df_alloc(dims[1], dims[0]) : NULL;
    column_t src = {.type = ok ? (col_type_t)tensor_dtype(t) : 0, .values = flat};
    char name[32];

    if (!ok)
        set_error("df_from_tensor: need a non-empty 1D or 2D tensor");
    for (size_t j = 0; df && j < dims[1]; j++){
        snprintf(name, sizeof(name), "c%zu", j);
        if (!fill_from_matrix(&df->cols[j], names ? names[j] : name, &src, dims, j)){
            df_free(df);
            df = NULL;
        }
    }
    tensor_release(flat);
    return df;
}

/**
 * @brief Sépare les caractéristiques et la cible d'un dataframe.
 * @param df Le dataframe.
 * @param target Nom de la colonne cible (numérique ou booléenne).
 * @param x Reçoit la matrice (lignes, colonnes) des autres colonnes numériques.
 * @param x_dtype Son dtype.
 * @param y Reçoit le vecteur (lignes) de la cible.
 * @param y_dtype Son dtype (DT_INT64 pour des étiquettes de classes, par exemple).
 * @return true en cas de succès, false sinon (df_error). x et y sont à libérer.
 */
bool df_split_xy(const dataframe_t *df, const char *target, tensor_t **x, dtype_t x_dtype,
                 tensor_t **y, dtype_t y_dtype)
{
    column_t *t = df_find(df, target);
    const char **names = t && x && y ? malloc((df->ncols + 1) * sizeof(char *)) : NULL;
    size_t k = 0;
    uint64_t rows = df ? df->nrows : 0;
    tensor_t *xs = NULL;
    tensor_t *ys = NULL;
    dataframe_t *one = NULL;

    if (t && (!x || !y || t->type == COL_STRING))
        set_error("df_split_xy: target '%s' must be numeric and x, y must not be NULL", target);
    for (size_t c = 0; names && c < df->ncols; c++)
        if (&df->cols[c] != t && df->cols[c].type != COL_STRING)
            names[k++] = df->cols[c].name;
    if (names && t->type != COL_STRING && k == 0)
        set_error("df_split_xy: no numeric feature column besides '%s'", target);
    if (names && t->type != COL_STRING && k > 0){
        xs = df_to_tensor(df, names, k, x_dtype);
        one = xs ? df_select(df, &target, 1) : NULL;
        ys = one ? df_to_tensor(one, NULL, 0, y_dtype) : NULL;
    }
    free(names);
    df_free(one);
    if (ys){
        uint64_t n = rows;
        tensor_t *flat = tensor_reshape(ys, 1, (const int64_t[]){(int64_t)n});

        tensor_release(ys);
        ys = flat;
    }
    if (!ys){
        tensor_release(xs);
        return false;
    }
    *x = xs;
    *y = ys;
    return true;
}
