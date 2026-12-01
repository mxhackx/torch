/**
 * @file
 * @brief Tailles, noms et promotion des dtypes.
 */
#include "main.h"

/** @brief Taille de chaque dtype. */
const size_t dt_sizes[DT_COUNT] = {
    #define X(enu, type, name, kind) [enu] = sizeof(type),
    #include "dtype_list.def"
    #undef X
};

/** @brief Nom de chaque dtype. */
char *const dt_names[DT_COUNT] = {
    #define X(enu, type, name, kind) #name,
    #include "dtype_list.def"
    #undef X
};

/** @brief Table de promotion. */
const dtype_t dt_promo[DT_COUNT][DT_COUNT] = {
    {DT_BOOL, DT_UINT8, DT_INT32, DT_INT64, DT_FLOAT32, DT_FLOAT64},
    {DT_UINT8, DT_UINT8, DT_INT32, DT_INT64, DT_FLOAT32, DT_FLOAT64},
    {DT_INT32, DT_INT32, DT_INT32, DT_INT64, DT_FLOAT32, DT_FLOAT64},
    {DT_INT64, DT_INT64, DT_INT64, DT_INT64, DT_FLOAT32, DT_FLOAT64},
    {DT_FLOAT32, DT_FLOAT32, DT_FLOAT32, DT_FLOAT32, DT_FLOAT32, DT_FLOAT64},
    {DT_FLOAT64, DT_FLOAT64, DT_FLOAT64, DT_FLOAT64, DT_FLOAT64, DT_FLOAT64}
};

/**
 * @brief Retourne la taille d'un élément.
 *
 * @param d Valeur d'un dtype.
 * @return La taille en octets, ou 0 si le dtype est invalide.
 */
size_t dtype_size(int d)
{
    if (!dtype_is_valid(d)) {
        set_error("dtype_size: invalid dtype %d", d);
        return 0;
    }
    return dt_sizes[d];
}

/**
 * @brief Retourne le nom d'un dtype.
 *
 * @param d Valeur d'un dtype.
 * @return Le nom, ou NULL si le dtype est invalide.
 */
const char *dtype_name(int d)
{
    if (!dtype_is_valid(d)) {
        set_error("dtype_name: invalid dtype %d", d);
        return NULL;
    }
    return dt_names[d];
}

/**
 * @brief Donne le type du résultat entre deux dtypes.
 *
 * @param a Premier dtype.
 * @param b Second dtype.
 * @return Le dtype promu ; 0 (aussi DT_BOOL) si un dtype est invalide.
 */
int dtype_promote(int a, int b)
{
    if (!dtype_is_valid(a) || !dtype_is_valid(b)) {
        set_error("dtype_promote: invalid dtype (%d, %d)", a, b);
        return 0;
    }
    return dt_promo[a][b];
}

/**
 * @brief Indique si une conversion suit la promotion.
 *
 * @param from Dtype d'origine.
 * @param to Dtype visé.
 * @return Non nul si la conversion est permise.
 */
int dtype_can_cast(int from, int to){
    if (!dtype_is_valid(from) || !dtype_is_valid(to)) {
        set_error("dtype_can_cast: invalid dtype (%d, %d)", from, to);
        return 0;
    }
    return dtype_promote(from, to) == to;
}
