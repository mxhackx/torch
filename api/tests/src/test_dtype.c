/*
** EPITECH PROJECT, 2026
** tensor_backend
** File description:
** dtype unit tests
*/
#include "main.h"
#include <criterion/criterion.h>
#include <string.h>
#include <math.h>

static const int invalid[] = {-1, DT_COUNT, DT_COUNT + 10};

Test(dtype, validity)
{
    for (int d = 0; d < DT_COUNT; d++)
        cr_assert(dtype_is_valid("test", d), "dtype %d", d);
    for (size_t i = 0; i < 3; i++)
        cr_assert_not(dtype_is_valid("test", invalid[i]));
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
        cr_assert_eq(dtype_promote(d, DT_INT32), -1);
        cr_assert_eq(dtype_promote(DT_INT32, d), -1);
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
    cr_assert_str_eq(last_error(), "dtype_size: 42 dtype is invalid");
    dtype_name(-1);
    cr_assert_str_eq(last_error(), "dtype_name: -1 dtype is invalid");
    dtype_promote(1, 42);
    cr_assert_str_eq(last_error(), "dtype_promote: 42 dtype is invalid");
    dtype_can_cast(42, 1);
    cr_assert_str_eq(last_error(), "dtype_can_cast: 42 dtype is invalid");
}


/* Compare two elements through apply_op; -1 if apply_op fails. */
static int cmp(tensor_op_t op, const void *va, const void *vb, dtype_t da, dtype_t db)
{
    uint8_t out = 2;
    int promoted = dtype_promote(da, db);

    if (apply_op("test", va, vb, da, db, (dtype_t)promoted, op, &out, DT_BOOL, OPK_CMP) < 0)
        return -1;
    return out;
}

/* 1 has the same meaning in every dtype, so all 36 pairs must be equal. */
Test(dtype, compare_every_pair)
{
    const uint8_t u = 1;
    const int32_t i = 1;
    const int64_t l = 1;
    const float f = 1.0f;
    const double d = 1.0;
    const void *one[DT_COUNT] = {&u, &u, &i, &l, &f, &d};

    for (int a = 0; a < DT_COUNT; a++)
        for (int b = 0; b < DT_COUNT; b++){
            cr_assert_eq(cmp(CMP_EQ, one[a], one[b], a, b), 1, "equal(%d, %d)", a, b);
            cr_assert_eq(cmp(CMP_LT, one[a], one[b], a, b), 0, "less(%d, %d)", a, b);
        }
}

Test(dtype, compare_order_and_nan)
{
    const uint8_t u = 200;
    const int32_t i = -5;
    const double d = -4.5;
    const double nan_value = NAN;

    cr_assert_eq(cmp(CMP_GT, &u, &i, DT_UINT8, DT_INT32), 1);
    cr_assert_eq(cmp(CMP_LT, &i, &d, DT_INT32, DT_FLOAT64), 1);
    cr_assert_eq(cmp(CMP_EQ, &nan_value, &d, DT_FLOAT64, DT_FLOAT64), 0);
    cr_assert_eq(cmp(CMP_LT, &d, &nan_value, DT_FLOAT64, DT_FLOAT64), 0);
    cr_assert_eq(cmp(CMP_NE, &nan_value, &nan_value, DT_FLOAT64, DT_FLOAT64), 1);
}

Test(dtype, compare_invalid_dtype)
{
    const int32_t i = 1;

    cr_assert_eq(apply_op("test", &i, &i, DT_INT32, DT_INT32, (dtype_t)DT_COUNT,
        CMP_EQ, &(uint8_t){0}, DT_BOOL, OPK_CMP), -1);
}

Test(dtype, apply_op_binary_unary_and_mixed_dtypes)
{
    const int32_t a = 5;
    const int32_t b = 3;
    const float half = 0.5f;
    const double four = 4.0;
    int32_t out_i = 0;
    double out_d = 0;

    cr_assert_eq(apply_op("test", &a, &b, DT_INT32, DT_INT32, DT_INT32,
        OP_SUB, &out_i, DT_INT32, OPK_BINARY), 0);
    cr_assert_eq(out_i, 2);
    cr_assert_eq(apply_op("test", &a, NULL, DT_INT32, DT_INT32, DT_INT32,
        UOP_NEG, &out_i, DT_INT32, OPK_UNARY), 0);
    cr_assert_eq(out_i, -5);
    cr_assert_eq(apply_op("test", &a, &half, DT_INT32, DT_FLOAT32, DT_FLOAT64,
        OP_ADD, &out_d, DT_FLOAT64, OPK_BINARY), 0);
    cr_assert_float_eq(out_d, 5.5, 1e-12);
    cr_assert_eq(apply_op("test", &four, NULL, DT_FLOAT64, DT_FLOAT64, DT_FLOAT64,
        UOP_SQRT, &out_d, DT_FLOAT64, OPK_UNARY), 0);
    cr_assert_float_eq(out_d, 2.0, 1e-12);
}

Test(dtype, apply_op_invalid_promoted_dtype_names_the_caller)
{
    const int32_t a = 1;
    int32_t out = 0;

    clear_error();
    cr_assert_eq(apply_op("test", &a, &a, DT_INT32, DT_INT32, (dtype_t)DT_COUNT,
        OP_ADD, &out, DT_INT32, OPK_BINARY), -1);
    cr_assert_str_eq(last_error(), "test: invalid promoted dtype 6");
}
