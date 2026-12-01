/**
 * @file
 * @brief Familles des dtypes : booléen, entier, flottant.
 */
#include "main.h"

/** @brief Famille de chaque dtype. */
const dtype_kind_t dt_kinds[DT_COUNT] = {
    #define X(enu, type, name, kind) [enu] = kind,
    #include "dtype_list.def"
    #undef X
};

/**
 * @brief Indique si une valeur est un dtype.
 *
 * @param d Valeur d'un dtype.
 * @return Non nul si valide.
 */
int dtype_is_valid(int d)
{
    return d >= 0 && d < DT_COUNT;
}

/**
 * @brief Indique si un dtype est flottant.
 *
 * @param d Valeur d'un dtype.
 * @return Non nul si flottant.
 */
int dtype_is_float(int d)
{
    return dtype_is_valid(d) && dt_kinds[d] == KIND_FLOAT;
}

/**
 * @brief Indique si un dtype est entier.
 *
 * @param d Valeur d'un dtype.
 * @return Non nul si entier.
 */
int dtype_is_int(int d)
{
    return dtype_is_valid(d) && dt_kinds[d] == KIND_INT;
}

/**
 * @brief Indique si un dtype est booléen.
 *
 * @param d Valeur d'un dtype.
 * @return Non nul si booléen.
 */
int dtype_is_bool(int d)
{
    return dtype_is_valid(d) && dt_kinds[d] == KIND_BOOL;
}
