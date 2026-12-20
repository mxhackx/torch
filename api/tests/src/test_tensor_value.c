/*
** EPITECH PROJECT, 2026
** tensor_backend
** File description:
** READ_AS, tensor_store_value, tensor_next_index and op_int_* tests
*/
#include "main.h"
#include <criterion/criterion.h>
#include <math.h>

Test(read_as, reads_every_dtype)
{
    const uint8_t b = 1;
    const uint8_t u = 200;
    const int32_t i32 = -7;
    const int64_t i64 = INT64_MIN;
    const float f32 = 1.5f;
    const double f64 = -2.25;
    const double nan_value = NAN;

    cr_assert_eq(READ_INT(&b, DT_BOOL), 1);
    cr_assert_eq(READ_AS(double, &b, DT_BOOL), 1.0);
    cr_assert_eq(READ_INT(&u, DT_UINT8), 200);
    cr_assert_eq(READ_AS(double, &u, DT_UINT8), 200.0);
    cr_assert_eq(READ_INT(&i32, DT_INT32), -7);
    cr_assert_eq(READ_AS(double, &i32, DT_INT32), -7.0);
    cr_assert_eq(READ_INT(&i64, DT_INT64), INT64_MIN);
    cr_assert_eq(READ_INT(&f32, DT_FLOAT32), 0, "a float reads as integer 0");
    cr_assert_eq(READ_AS(double, &f32, DT_FLOAT32), 1.5);
    cr_assert_eq(READ_INT(&f64, DT_FLOAT64), 0);
    cr_assert_eq(READ_AS(double, &f64, DT_FLOAT64), -2.25);
    cr_assert_eq(READ_INT(&nan_value, DT_FLOAT64), 0, "NaN never reaches an int cast");
}

Test(read_as, null_pointer_reads_zero)
{
    cr_assert_eq(READ_AS(int64_t, NULL, DT_INT32), 0);
    cr_assert_eq(READ_AS(double, NULL, DT_FLOAT64), 0.0);
}

Test(tensor_store_value, writes_every_dtype)
{
    uint8_t b = 7;
    uint8_t u = 0;
    int32_t i32 = 0;
    int64_t i64 = 0;
    float f32 = 0;
    double f64 = 0;

    tensor_store_value(&b, DT_BOOL, 5, 0.0);
    cr_assert_eq(b, 1, "a bool is normalised to 0 or 1");
    tensor_store_value(&b, DT_BOOL, 0, 9.0);
    cr_assert_eq(b, 0, "a bool ignores the float value");
    tensor_store_value(&u, DT_UINT8, 300, 0.0);
    cr_assert_eq(u, 44, "uint8 keeps the low byte");
    tensor_store_value(&i32, DT_INT32, -5, 0.0);
    cr_assert_eq(i32, -5);
    tensor_store_value(&i64, DT_INT64, INT64_MAX, 0.0);
    cr_assert_eq(i64, INT64_MAX);
    tensor_store_value(&f32, DT_FLOAT32, 0, 0.1);
    cr_assert_eq(f32, 0.1f, "float32 rounds the double");
    tensor_store_value(&f64, DT_FLOAT64, 0, 0.1);
    cr_assert_eq(f64, 0.1);
}

Test(tensor_next_index, walks_in_row_major_order_and_wraps)
{
    const uint64_t shape[3] = {2, 3, 2};
    tensor_t *t = tensor_zeros(3, shape, 3, DT_UINT8);
    uint64_t idx[3] = {0, 0, 0};
    const uint64_t expected[4][3] = {{0, 0, 1}, {0, 1, 0}, {0, 1, 1}, {0, 2, 0}};

    cr_assert_not_null(t, "%s", last_error());
    for (int n = 0; n < 4; n++){
        tensor_next_index(t, idx);
        cr_assert_eq(memcmp(idx, expected[n], sizeof(idx)), 0, "step %d", n);
    }
    for (int n = 4; n < 12; n++)
        tensor_next_index(t, idx);
    cr_assert(idx[0] == 0 && idx[1] == 0 && idx[2] == 0,
        "after the last element every index is back to 0");
    tensor_release(t);
}

Test(tensor_next_index, scalar_has_nothing_to_advance)
{
    tensor_t *t = tensor_zeros(0, NULL, 0, DT_UINT8);
    uint64_t idx[1] = {0};

    cr_assert_not_null(t, "%s", last_error());
    tensor_next_index(t, idx);
    cr_assert_eq(idx[0], 0);
    tensor_release(t);
}

Test(op_int_div, handles_zero_and_minus_one)
{
    cr_assert_eq(op_int_div(7, 2), 3);
    cr_assert_eq(op_int_div(-7, 2), -3);
    cr_assert_eq(op_int_div(7, 0), 0);
    cr_assert_eq(op_int_div(INT64_MIN, -1), INT64_MIN);
    cr_assert_eq(op_int_div(5, -1), -5);
}

Test(op_int_mod, handles_zero_and_minus_one)
{
    cr_assert_eq(op_int_mod(7, 3), 1);
    cr_assert_eq(op_int_mod(-7, 3), -1);
    cr_assert_eq(op_int_mod(7, 0), 0);
    cr_assert_eq(op_int_mod(INT64_MIN, -1), 0);
}

Test(op_int_pow, covers_exponent_cases)
{
    cr_assert_eq(op_int_pow(2, 0), 1);
    cr_assert_eq(op_int_pow(0, 0), 1);
    cr_assert_eq(op_int_pow(2, 62), (int64_t)1 << 62);
    cr_assert_eq(op_int_pow(-3, 3), -27);
    cr_assert_eq(op_int_pow(2, 64), 0, "overflow wraps to zero");
    cr_assert_eq(op_int_pow(1, -5), 1);
    cr_assert_eq(op_int_pow(-1, -2), 1);
    cr_assert_eq(op_int_pow(-1, -3), -1);
    cr_assert_eq(op_int_pow(2, -1), 0);
    cr_assert_eq(op_int_pow(0, -1), 0);
}
