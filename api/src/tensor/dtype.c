/**
 * @file
 * @brief Tables des tailles, noms et promotions de dtypes (fonctions dtype_* dans macros.h).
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
