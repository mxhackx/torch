#include "main.h"

const size_t dt_sizes[DT_COUNT] = {
    #define X(enu, type, name, kind) [enu] = sizeof(type),
    #include "dtype_list.def"
    #undef X
};

const dtype_kind_t dt_kinds[DT_COUNT] = {
    #define X(enu, type, name, kind) [enu] = kind,
    #include "dtype_list.def"
    #undef X
};

char *const dt_names[DT_COUNT] = {
    #define X(enu, type, name, kind) #name,
    #include "dtype_list.def"
    #undef X
};

const dtype_t dt_promo[DT_COUNT][DT_COUNT] = {
    {DT_BOOL, DT_UINT8, DT_INT32, DT_INT64, DT_FLOAT32, DT_FLOAT64},
    {DT_UINT8, DT_UINT8, DT_INT32, DT_INT64, DT_FLOAT32, DT_FLOAT64},
    {DT_INT32, DT_INT32, DT_INT32, DT_INT64, DT_FLOAT32, DT_FLOAT64},
    {DT_INT64, DT_INT64, DT_INT64, DT_INT64, DT_FLOAT32, DT_FLOAT64},
    {DT_FLOAT32, DT_FLOAT32, DT_FLOAT32, DT_FLOAT32, DT_FLOAT32, DT_FLOAT64},
    {DT_FLOAT64, DT_FLOAT64, DT_FLOAT64, DT_FLOAT64, DT_FLOAT64, DT_FLOAT64}
};

int dtype_is_valid(int d)
{
    return d >= 0 && d < DT_COUNT;
}

int dtype_is_float(int d)
{
    return dtype_is_valid(d) && dt_kinds[d] == KIND_FLOAT;
}

int dtype_is_int(int d)
{
    return dtype_is_valid(d) && dt_kinds[d] == KIND_INT;
}

int dtype_is_bool(int d)
{
    return dtype_is_valid(d) && dt_kinds[d] == KIND_BOOL;
}

size_t dtype_size(int d)
{
    if (!dtype_is_valid(d)) {
        set_error("dtype_size: invalid dtype %d", d);
        return 0;
    }
    return dt_sizes[d];
}

const char *dtype_name(int d)
{
    if (!dtype_is_valid(d)) {
        set_error("dtype_name: invalid dtype %d", d);
        return NULL;
    }
    return dt_names[d];
}

int dtype_promote(int a, int b)
{
    if (!dtype_is_valid(a) || !dtype_is_valid(b)) {
        set_error("dtype_promote: invalid dtype (%d, %d)", a, b);
        return 0;
    }
    return dt_promo[a][b];
}

int dtype_can_cast(int from, int to){
    if (!dtype_is_valid(from) || !dtype_is_valid(to)) {
        set_error("dtype_can_cast: invalid dtype (%d, %d)", from, to);
        return 0;
    }
    return dtype_promote(from, to) == to;
}
