/**
 * @file
 * @brief Types du module tensor : dtype et tenseur.
 */
#ifndef TENSOR_STRUCT_H
    #define TENSOR_STRUCT_H
/** @brief Nombre maximal de dimensions. */
    #define MAX_NDIM 8
    #include "include.h"
    #include "../../storage/include/main.h"
/** @brief Famille d'un dtype. */
typedef enum dtype_kind {
    KIND_BOOL,
    KIND_INT,
    KIND_FLOAT
} dtype_kind_t;

/** @brief Type des éléments d'un tenseur. */
typedef enum dtype {
    #define X(enu, type, name, kind) enu,
    #include "dtype_list.def"
    #undef X
    DT_COUNT
} dtype_t;

_Static_assert(sizeof(float)  == 4, "float32 assumed");
_Static_assert(sizeof(double) == 8, "float64 assumed");
_Static_assert(DT_BOOL == 0 && DT_UINT8 == 1 && DT_INT32 == 2 &&
               DT_INT64 == 3 && DT_FLOAT32 == 4 && DT_FLOAT64 == 5,
               "dtype_list.def order changed: fix dt_promo");

/** @brief Vue typée et multidimensionnelle sur un storage. */
typedef struct tensor {
    storage_t *storage; /**< Données. */
    uint64_t shape[MAX_NDIM]; /**< Taille de chaque dimension, ordre (z, y, x). */
    uint64_t strides[MAX_NDIM]; /**< Pas de chaque dimension, en éléments. */
    uint8_t ndim; /**< Nombre de dimensions. */
    uint64_t offset; /**< Premier élément, en éléments. */
    dtype_t dtype; /**< Type des éléments. */
} tensor_t;

#endif
