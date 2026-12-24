/**
 * @file
 * @brief Table des familles de dtypes (les fonctions dtype_* sont dans macros.h).
 */
#include "main.h"

/** @brief Famille de chaque dtype. */
const dtype_kind_t dt_kinds[DT_COUNT] = {
    #define X(enu, type, name, kind) [enu] = kind,
    #include "dtype_list.def"
    #undef X
};
