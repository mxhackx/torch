/*
** EPITECH PROJECT, 2026
** tensor_backend
** File description:
** dtype unit tests
*/
#include "main.h"
#include <criterion/criterion.h>

static const int invalid[] = {-1, DT_COUNT, DT_COUNT + 10};

Test(dtype, validity)
{
    for (int d = 0; d < DT_COUNT; d++)
        cr_assert(dtype_is_valid(d), "dtype %d", d);
    for (size_t i = 0; i < 3; i++)
        cr_assert_not(dtype_is_valid(invalid[i]));
}

Test(dtype, kinds)
{
    cr_assert(dtype_is_bool(DT_BOOL));
    cr_assert(dtype_is_int(DT_UINT8));
    cr_assert(dtype_is_int(DT_INT32));
    cr_assert(dtype_is_int(DT_INT64));
    cr_assert(dtype_is_float(DT_FLOAT32));
    cr_assert(dtype_is_float(DT_FLOAT64));
    for (int d = 0; d < DT_COUNT; d++)
        cr_assert_eq(dtype_is_bool(d) + dtype_is_int(d)
            + dtype_is_float(d), 1, "dtype %d", d);
}

Test(dtype, sizes)
{
    cr_assert_eq(dtype_size(DT_BOOL), 1);
    cr_assert_eq(dtype_size(DT_UINT8), 1);
    cr_assert_eq(dtype_size(DT_INT32), 4);
    cr_assert_eq(dtype_size(DT_INT64), 8);
    cr_assert_eq(dtype_size(DT_FLOAT32), 4);
    cr_assert_eq(dtype_size(DT_FLOAT64), 8);
}

Test(dtype, names)
{
    cr_assert_str_eq(dtype_name(DT_BOOL), "bool");
    cr_assert_str_eq(dtype_name(DT_UINT8), "uint8");
    cr_assert_str_eq(dtype_name(DT_INT32), "int32");
    cr_assert_str_eq(dtype_name(DT_INT64), "int64");
    cr_assert_str_eq(dtype_name(DT_FLOAT32), "float32");
    cr_assert_str_eq(dtype_name(DT_FLOAT64), "float64");
}

Test(dtype, invalid_arguments)
{
    for (size_t i = 0; i < 3; i++) {
        int d = invalid[i];

        cr_assert_not(dtype_is_bool(d));
        cr_assert_not(dtype_is_int(d));
        cr_assert_not(dtype_is_float(d));
        cr_assert_eq(dtype_size(d), 0);
        cr_assert_null(dtype_name(d));
        cr_assert_eq(dtype_promote(d, DT_INT32), 0);
        cr_assert_eq(dtype_promote(DT_INT32, d), 0);
        cr_assert_not(dtype_can_cast(d, DT_INT32));
        cr_assert_not(dtype_can_cast(DT_INT32, d));
    }
}

/* The enum is ordered by rank: promotion always picks the highest one. */
Test(dtype, promote_table)
{
    for (int a = 0; a < DT_COUNT; a++)
        for (int b = 0; b < DT_COUNT; b++)
            cr_assert_eq(dtype_promote(a, b), a > b ? a : b,
                "promote(%d, %d)", a, b);
}

Test(dtype, can_cast)
{
    for (int from = 0; from < DT_COUNT; from++)
        for (int to = 0; to < DT_COUNT; to++)
            cr_assert_eq(dtype_can_cast(from, to), from <= to,
                "can_cast(%d, %d)", from, to);
}

Test(dtype, error_messages)
{
    clear_error();
    dtype_size(42);
    cr_assert_str_eq(last_error(), "dtype_size: invalid dtype 42");
    dtype_name(-1);
    cr_assert_str_eq(last_error(), "dtype_name: invalid dtype -1");
    dtype_promote(1, 42);
    cr_assert_str_eq(last_error(), "dtype_promote: invalid dtype (1, 42)");
    dtype_can_cast(42, 1);
    cr_assert_str_eq(last_error(), "dtype_can_cast: invalid dtype (42, 1)");
}
