/*
** EPITECH PROJECT, 2026
** tensor_backend
** File description:
** sum, mean, max, min, argmax and argmin unit tests
*/
#include "main.h"
#include <criterion/criterion.h>
#include <math.h>
#include <string.h>

static const uint64_t shape23[2] = {2, 3};

static tensor_t *ints(void)
{
    const int32_t v[6] = {1, 9, 3, 7, 2, 7};

    return tensor_from_data(v, sizeof(v), 2, shape23, 2, DT_INT32);
}

static void expect_i64(tensor_t *t, size_t n, const int64_t *data)
{
    cr_assert_not_null(t, "%s", last_error());
    cr_assert_eq(t->dtype, DT_INT64);
    cr_assert_eq(tensor_numel(t), n);
    cr_assert_arr_eq(tensor_const_data(t), data, n * sizeof(*data));
    tensor_release(t);
}

static void expect_i32(tensor_t *t, size_t n, const int32_t *data)
{
    cr_assert_not_null(t, "%s", last_error());
    cr_assert_eq(t->dtype, DT_INT32);
    cr_assert_eq(tensor_numel(t), n);
    cr_assert_arr_eq(tensor_const_data(t), data, n * sizeof(*data));
    tensor_release(t);
}

Test(tensor_reduce, sum_on_each_axis)
{
    const int64_t cols[3] = {8, 11, 10};
    const int64_t rows[2] = {13, 16};
    tensor_t *t = ints();

    expect_i64(tensor_sum(t, 0, false), 3, cols);
    expect_i64(tensor_sum(t, 1, false), 2, rows);
    expect_i64(tensor_sum(t, -1, false), 2, rows);
    tensor_release(t);
}

Test(tensor_reduce, keepdim)
{
    tensor_t *t = ints();
    tensor_t *r = tensor_sum(t, 1, true);

    cr_assert_not_null(r, "%s", last_error());
    cr_assert_eq(r->ndim, 2);
    cr_assert_eq(r->shape[0], 2);
    cr_assert_eq(r->shape[1], 1);
    cr_assert(tensor_is_valid("test", r), "%s", last_error());
    tensor_release(r);
    tensor_release(t);
}

Test(tensor_reduce, extremums_and_first_position)
{
    const int32_t max[2] = {9, 7};
    const int32_t min[2] = {1, 2};
    const int64_t amax[2] = {1, 0};
    const int64_t amin[2] = {0, 1};
    tensor_t *t = ints();

    expect_i32(tensor_max(t, 1, false), 2, max);
    expect_i32(tensor_min(t, 1, false), 2, min);
    expect_i64(tensor_argmax(t, 1, false), 2, amax);
    expect_i64(tensor_argmin(t, 1, false), 2, amin);
    tensor_release(t);
}

Test(tensor_reduce, transposed_view)
{
    const int64_t rows[2] = {13, 16};
    tensor_t *t = ints();
    tensor_t *v = tensor_transpose(t, 0, 1);

    expect_i64(tensor_sum(v, 0, false), 2, rows);
    tensor_release(v);
    tensor_release(t);
}

Test(tensor_reduce, mean_and_nan)
{
    const float v[3] = {1.0f, NAN, 5.0f};
    const float w[3] = {1.0f, 2.0f, 6.0f};
    const uint64_t shape[1] = {3};
    const int64_t one = 1;
    tensor_t *a = tensor_from_data(v, sizeof(v), 1, shape, 1, DT_FLOAT32);
    tensor_t *b = tensor_from_data(w, sizeof(w), 1, shape, 1, DT_FLOAT32);
    tensor_t *mean = tensor_mean(b, 0, false);
    tensor_t *max = tensor_max(a, 0, false);
    tensor_t *min = tensor_min(a, 0, false);

    cr_assert_not_null(mean, "%s", last_error());
    cr_assert_float_eq(*(const float *)tensor_const_data(mean), 3.0f, 1e-6);
    cr_assert(isnan(*(const float *)tensor_const_data(max)));
    cr_assert(isnan(*(const float *)tensor_const_data(min)));
    expect_i64(tensor_argmax(a, 0, false), 1, &one);
    expect_i64(tensor_argmin(a, 0, false), 1, &one);
    tensor_release(min);
    tensor_release(max);
    tensor_release(mean);
    tensor_release(b);
    tensor_release(a);
}

Test(tensor_reduce, empty_axis)
{
    const uint64_t shape[2] = {2, 0};
    const int64_t zeros[2] = {0, 0};
    tensor_t *t = tensor_empty(2, shape, 2, DT_INT32);

    expect_i64(tensor_sum(t, 1, false), 2, zeros);
    cr_assert_null(tensor_max(t, 1, false));
    cr_assert_str_eq(last_error(), "tensor_max: axis 1 is empty");
    tensor_release(t);
}

Test(tensor_reduce, errors)
{
    tensor_t *t = ints();

    cr_assert_null(tensor_sum(t, 2, false));
    cr_assert_not_null(strstr(last_error(), "tensor_sum: axis 2"));
    cr_assert_null(tensor_min(t, -3, false));
    cr_assert_null(tensor_mean(t, 0, false));
    cr_assert_not_null(strstr(last_error(), "tensor_mean: dtype int32"));
    cr_assert_null(tensor_argmax(NULL, 0, false));
    cr_assert_str_eq(last_error(), "tensor_argmax: tensor is NULL");
    tensor_release(t);
}
