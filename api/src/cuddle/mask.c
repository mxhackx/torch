/**
 * @file
 * @brief Masques de lignes : comparaison d'une colonne à une valeur, et, ou, non.
 */
#include "main.h"

/**
 * @brief Crée un masque de n lignes, à zéro.
 * @param caller Nom de la fonction publique.
 * @param n Nombre de lignes (au moins 1).
 * @return Le tenseur DT_BOOL, ou NULL (df_error).
 */
static tensor_t *new_mask(const char *caller, size_t n)
{
    uint64_t shape = n;
    tensor_t *m = n ? tensor_zeros(1, &shape, DT_BOOL) : NULL;

    if (!m)
        set_error("%s: cannot build a mask for a dataframe with no rows", caller);
    return m;
}

/**
 * @brief Traduit le signe d'une comparaison en réponse.
 * @param sign -1, 0 ou 1 (résultat de la comparaison gauche / droite).
 * @param op L'opérateur.
 * @return true si la relation est vérifiée.
 */
static bool holds(int sign, cmp_op_t op)
{
    switch (op){
        #define CMP(id, cop) case DF_##id: return sign cop 0;
        #include "cmp_list.def"
        #undef CMP
        default: return false;
    }
}

/**
 * @brief Masque des lignes où la colonne numérique ou booléenne vérifie la comparaison.
 * @param df Le dataframe.
 * @param column La colonne (pas de texte).
 * @param op L'opérateur.
 * @param value La valeur de comparaison.
 * @return Un masque DT_BOOL (à libérer), ou NULL (df_error). Une valeur manquante donne faux.
 */
tensor_t *df_where_num(const dataframe_t *df, const char *column, cmp_op_t op, double value)
{
    column_t *c = df_find(df, column);
    tensor_t *m;
    double v;

    if (c && c->type == COL_STRING){
        set_error("df_where_num: column '%s' is a text column, use df_where_str", column);
        return NULL;
    }
    m = c ? new_mask("df_where_num", df->nrows) : NULL;
    for (size_t r = 0; m && r < df->nrows; r++){
        v = column_number(c, r);
        ((uint8_t *)tensor_data(m))[r] = !isnan(v) && holds((v > value) - (v < value), op);
    }
    return m;
}

/**
 * @brief Masque des lignes où la colonne de texte vérifie la comparaison.
 * @param df Le dataframe.
 * @param column La colonne de texte.
 * @param op L'opérateur (ordre lexicographique pour <, <=, >, >=).
 * @param value Le texte de comparaison.
 * @return Un masque DT_BOOL (à libérer), ou NULL (df_error). Une valeur manquante donne faux.
 */
tensor_t *df_where_str(const dataframe_t *df, const char *column, cmp_op_t op, const char *value)
{
    column_t *c = df_find(df, column);
    tensor_t *m;

    if (c && (c->type != COL_STRING || !value)){
        set_error("df_where_str: column '%s' is not a text column (or value is NULL)", column);
        return NULL;
    }
    m = c ? new_mask("df_where_str", df->nrows) : NULL;
    for (size_t r = 0; m && r < df->nrows; r++)
        ((uint8_t *)tensor_data(m))[r] = c->strings[r] && holds(strcmp(c->strings[r], value), op);
    return m;
}

/**
 * @brief Combine deux masques ligne à ligne.
 * @param a Premier masque.
 * @param b Second masque (NULL pour un non).
 * @param mode 0 : et, 1 : ou, 2 : non.
 * @return Le masque résultat, ou NULL (df_error).
 */
static tensor_t *combine(const tensor_t *a, const tensor_t *b, int mode)
{
    tensor_t *out = NULL;
    const uint8_t *x = a ? tensor_const_data(a) : NULL;
    const uint8_t *y = b ? tensor_const_data(b) : NULL;

    if (!a || tensor_dtype(a) != DT_BOOL || tensor_ndim(a) != 1
        || (mode != 2 && (!b || tensor_dtype(b) != DT_BOOL || tensor_numel(a) != tensor_numel(b)))){
        set_error("df_mask: masks must be 1D bool tensors of the same size");
        return NULL;
    }
    out = new_mask("df_mask", tensor_numel(a));
    for (size_t r = 0; out && r < tensor_numel(a); r++)
        ((uint8_t *)tensor_data(out))[r] = mode == 0 ? (x[r] && y[r])
                                           : mode == 1 ? (x[r] || y[r]) : !x[r];
    return out;
}

/** @brief Et logique de deux masques. @param a Premier. @param b Second. @return Le masque. */
tensor_t *df_mask_and(const tensor_t *a, const tensor_t *b)
{
    return combine(a, b, 0);
}

/** @brief Ou logique de deux masques. @param a Premier. @param b Second. @return Le masque. */
tensor_t *df_mask_or(const tensor_t *a, const tensor_t *b)
{
    return combine(a, b, 1);
}

/** @brief Non logique d'un masque. @param a Le masque. @return Le masque inversé. */
tensor_t *df_mask_not(const tensor_t *a)
{
    return combine(a, NULL, 2);
}
