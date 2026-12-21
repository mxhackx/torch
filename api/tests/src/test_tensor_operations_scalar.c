/*
** EPITECH PROJECT, 2026
** tensor_backend
** File description:
** tensor_<op>_scalar and tensor_<op>_broadcast unit tests
*/
#include "main.h"
#include <criterion/criterion.h>
#include <string.h>

static const uint64_t shape3[1] = {3};

static tensor_t *ints(void)
{
    const int32_t v[3] = {1, 2, 3};

    return tensor_from_data(v, sizeof(v), 1, shape3, 1, DT_INT32);
}

static void expect_f64(tensor_t *t, const double *want, size_t n)
{
    const double *p;

    cr_assert_not_null(t, "%s", last_error());
    cr_assert_eq(t->dtype, DT_FLOAT64);
    cr_assert_eq(tensor_numel(t), n);
    p = tensor_const_data(t);
    for (size_t i = 0; i < n; i++)
        cr_assert_float_eq(p[i], want[i], 1e-9, "index %zu", i);
    tensor_release(t);
}

Test(tensor_scalar_ops, every_operation_computes_tensor_op_number)
{
    tensor_t *t = ints();
    const double v = 1.5;
    const double add[3] = {2.5, 3.5, 4.5};
    const double sub[3] = {-0.5, 0.5, 1.5};
    const double mul[3] = {1.5, 3.0, 4.5};
    const double div[3] = {1.0 / 1.5, 2.0 / 1.5, 2.0};
    const double mod[3] = {1.0, 0.5, 0.0};
    const double pow[3] = {1.0, 2.8284271247461903, 5.196152422706632};

    expect_f64(tensor_add_scalar(t, &v, DT_FLOAT64), add, 3);
    expect_f64(tensor_sub_scalar(t, &v, DT_FLOAT64), sub, 3);
    expect_f64(tensor_mul_scalar(t, &v, DT_FLOAT64), mul, 3);
    expect_f64(tensor_div_scalar(t, &v, DT_FLOAT64), div, 3);
    expect_f64(tensor_mod_scalar(t, &v, DT_FLOAT64), mod, 3);
    expect_f64(tensor_pow_scalar(t, &v, DT_FLOAT64), pow, 3);
    tensor_release(t);
}

Test(tensor_scalar_ops, integer_scalar_keeps_integer_dtype)
{
    tensor_t *t = ints();
    const int32_t two = 2;
    const int64_t big = 10;
    const int32_t mul[3] = {2, 4, 6};
    const int64_t add[3] = {11, 12, 13};
    tensor_t *out = tensor_mul_scalar(t, &two, DT_INT32);

    cr_assert_not_null(out, "%s", last_error());
    cr_assert_eq(out->dtype, DT_INT32);
    cr_assert_arr_eq(tensor_const_data(out), mul, sizeof(mul));
    tensor_release(out);
    out = tensor_add_scalar(t, &big, DT_INT64);
    cr_assert_not_null(out, "%s", last_error());
    cr_assert_eq(out->dtype, DT_INT64);
    cr_assert_arr_eq(tensor_const_data(out), add, sizeof(add));
    tensor_release(out);
    tensor_release(t);
}

Test(tensor_scalar_ops, float32_tensor_with_float32_scalar_stays_float32)
{
    const float v[2] = {1.0f, 2.0f};
    const float half = 0.5f;
    const uint64_t shape[1] = {2};
    tensor_t *t = tensor_from_data(v, sizeof(v), 1, shape, 1, DT_FLOAT32);
    tensor_t *out = tensor_mul_scalar(t, &half, DT_FLOAT32);
    const float *p;

    cr_assert_not_null(out, "%s", last_error());
    cr_assert_eq(out->dtype, DT_FLOAT32);
    p = tensor_const_data(out);
    cr_assert_float_eq(p[0], 0.5f, 1e-6);
    cr_assert_float_eq(p[1], 1.0f, 1e-6);
    tensor_release(out);
    tensor_release(t);
}

Test(tensor_scalar_ops, errors_name_the_function)
{
    tensor_t *t = ints();
    const int32_t zero = 0;
    const int32_t one = 1;

    cr_assert_null(tensor_add_scalar(NULL, &one, DT_INT32));
    cr_assert_str_eq(last_error(), "tensor_add_scalar: tensor is NULL");
    cr_assert_null(tensor_pow_scalar(t, NULL, DT_INT32));
    cr_assert_str_eq(last_error(), "tensor_pow_scalar: value is NULL");
    cr_assert_null(tensor_sub_scalar(t, &one, (dtype_t)99));
    cr_assert_not_null(strstr(last_error(), "tensor_sub_scalar: 99 dtype is invalid"));
    cr_assert_null(tensor_div_scalar(t, &zero, DT_INT32));
    cr_assert_str_eq(last_error(), "tensor_div_scalar: integer division by zero");
    tensor_release(t);
}

Test(tensor_broadcast_ops, matrix_and_vector)
{
    const uint64_t s23[2] = {2, 3};
    const int32_t m[6] = {1, 2, 3, 4, 5, 6};
    const int32_t row[3] = {10, 20, 30};
    const int32_t sum[6] = {11, 22, 33, 14, 25, 36};
    const int32_t diff[6] = {-9, -18, -27, -6, -15, -24};
    tensor_t *a = tensor_from_data(m, sizeof(m), 2, s23, 2, DT_INT32);
    tensor_t *b = tensor_from_data(row, sizeof(row), 1, shape3, 1, DT_INT32);
    tensor_t *out = tensor_add_broadcast(a, b);

    cr_assert_not_null(out, "%s", last_error());
    cr_assert_arr_eq(tensor_const_data(out), sum, sizeof(sum));
    tensor_release(out);
    out = tensor_sub_broadcast(a, b);
    cr_assert_not_null(out, "%s", last_error());
    cr_assert_arr_eq(tensor_const_data(out), diff, sizeof(diff));
    tensor_release(out);
    tensor_release(a);
    tensor_release(b);
}

Test(tensor_broadcast_ops, errors)
{
    const uint64_t s23[2] = {2, 3};
    const uint64_t s4[1] = {4};
    const int32_t m[6] = {1, 2, 3, 4, 5, 6};
    const int32_t w[4] = {1, 2, 3, 4};
    tensor_t *a = tensor_from_data(m, sizeof(m), 2, s23, 2, DT_INT32);
    tensor_t *b = tensor_from_data(w, sizeof(w), 1, s4, 1, DT_INT32);

    cr_assert_null(tensor_mul_broadcast(a, b));
    cr_assert_not_null(strstr(last_error(), "incompatible"));
    cr_assert_null(tensor_div_broadcast(NULL, b));
    cr_assert_str_eq(last_error(), "tensor_div_broadcast: tensor is NULL");
    tensor_release(a);
    tensor_release(b);
}
