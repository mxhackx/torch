#ifndef TENSOR_STRUCT_H
    #define TENSOR_STRUCT_H
    #define MAX_NDIM 8
    #include "include.h"
    #include "../../storage/include/main.h"
typedef enum dtype_kind {
    KIND_BOOL,
    KIND_INT,
    KIND_FLOAT
} dtype_kind_t;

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

typedef struct tensor {
    storage_t *storage;
    uint64_t shape[MAX_NDIM];
    uint64_t strides[MAX_NDIM];
    uint8_t ndim;
    uint64_t offset;
    dtype_t dtype;
} tensor_t;

#endif
