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
    size_t offset; /**< Premier élément, en éléments. */
    dtype_t dtype; /**< Type des éléments. */
} tensor_t;

/** @brief Opération binaire élément par élément. */
typedef enum tensor_op {
    #define BINARY_OP(enu, name, op_i, op_f) enu,
    #define BINARY_OP_CUSTOM(enu, name) enu,
    #include "binary_op_list.def"
    #undef BINARY_OP
    #undef BINARY_OP_CUSTOM
    OP_COUNT
} tensor_op_t;

/** @brief Opération unaire élément par élément. */
typedef enum tensor_unary_op {
    #define UNARY_OP(enu, name, op_i, op_f, out) enu,
    #define UNARY_OP_CUSTOM(enu, name) enu,
    #include "unary_op_list.def"
    #undef UNARY_OP
    #undef UNARY_OP_CUSTOM
    UOP_COUNT
} tensor_unary_op_t;

/** @brief Comparaison élément par élément. */
typedef enum tensor_comp {
    #define COMPARE_OP(enu, name, op) enu,
    #include "compare_list.def"
    #undef COMPARE_OP
    CMP_COUNT,
} tensor_comp_t;

/** @brief Réduction le long d'un axe. */
typedef enum tensor_reduce {
    REDUCE_SUM,
    REDUCE_MEAN,
    REDUCE_MAX,
    REDUCE_MIN,
    REDUCE_ARGMAX,
    REDUCE_ARGMIN
} tensor_reduce_t;

/** @brief Calculs fournis par l'appelant pour une opération binaire. */
typedef struct binary_fns {
    int64_t (*i)(int64_t x, int64_t y); /**< Entiers, bool et uint8. */
    double (*f)(double x, double y); /**< Flottants. */
} binary_fns_t;

/** @brief Calculs fournis par l'appelant pour une opération unaire. */
typedef struct unary_fns {
    int64_t (*i)(int64_t x); /**< Entiers, bool et uint8. */
    double (*f)(double x); /**< Flottants. */
} unary_fns_t;

#endif
