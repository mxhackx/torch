#include "main.h"

const dtype_kind_t dt_kinds[DT_COUNT] = {
    #define X(enu, type, name, kind) [enu] = kind,
    #include "dtype_list.def"
    #undef X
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
