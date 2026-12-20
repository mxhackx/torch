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
 * @param caller Nom de la fonction appelante pour le message d'erreur, ou NULL.
 * @param d Valeur d'un dtype.
 * @return Non nul si valide.
 */
int dtype_is_valid(const char *caller, int d)
{
    if (d < 0 || d >= DT_COUNT){
        if (!caller){
            set_error("dtype_is_valid: %d dtype is invalid", d);
            return (0);
        }
        set_error("%s: %d dtype is invalid", caller, d);
        return (0);
    }
    return (1);
}

/**
 * @brief Indique si un dtype est flottant.
 *
 * @param d Valeur d'un dtype.
 * @return Non nul si flottant.
 */
int dtype_is_float(int d)
{
    return dtype_is_valid("dtype_is_float", d) && dt_kinds[d] == KIND_FLOAT;
}

/**
 * @brief Indique si un dtype est entier.
 *
 * @param d Valeur d'un dtype.
 * @return Non nul si entier.
 */
int dtype_is_int(int d)
{
    return dtype_is_valid("dtype_is_int", d) && dt_kinds[d] == KIND_INT;
}

/**
 * @brief Indique si un dtype est booléen.
 *
 * @param d Valeur d'un dtype.
 * @return Non nul si booléen.
 */
int dtype_is_bool(int d)
{
    return dtype_is_valid("dtype_is_bool", d) && dt_kinds[d] == KIND_BOOL;
}

/**
 * @brief Donne la famille d'un dtype.
 *
 * @param d Valeur d'un dtype.
 * @return KIND_BOOL, KIND_INT ou KIND_FLOAT, ou -1 si le dtype est invalide.
 */
int dtype_kind(int d)
{
    if (!dtype_is_valid("dtype_kind", d))
        return (-1);
    return dt_kinds[d];
}
