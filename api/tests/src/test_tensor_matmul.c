/*
** EPITECH PROJECT, 2026
** tensor_backend
** File description:
** dot and matmul unit tests
*/
#include "main.h"
#include <criterion/criterion.h>
#include <string.h>

static const int32_t values[6] = {1, 2, 3, 4, 5, 6};

static tensor_t *matrix(uint64_t rows, uint64_t cols)
{
    const uint64_t shape[2] = {rows, cols};

    return tensor_from_data(values, sizeof(values), 2, shape, DT_INT32);
}

static tensor_t *vector(uint64_t n)
{
    return tensor_from_data(values, n * sizeof(*values), 1, &n, DT_INT32);
}

static void expect(tensor_t *t, uint8_t ndim, size_t n, const int32_t *data)
{
    cr_assert_not_null(t, "%s", last_error());
    cr_assert_eq(t->ndim, ndim);
    cr_assert_eq(tensor_numel(t), n);
    cr_assert_arr_eq(tensor_const_data(t), data, n * sizeof(*data));
    tensor_release(t);
}

Test(tensor_matmul, matrices_and_vectors)
{
    const int32_t mm[4] = {22, 28, 49, 64};
    const int32_t mv[2] = {14, 32};
    const int32_t vm[3] = {9, 12, 15};
    const int32_t scalar = 14;
    tensor_t *a = matrix(2, 3);
    tensor_t *b = matrix(3, 2);
    tensor_t *x = vector(3);
    tensor_t *y = vector(2);

    expect(tensor_matmul(a, b), 2, 4, mm);
    expect(tensor_matmul(a, x), 1, 2, mv);
    expect(tensor_matmul(y, a), 1, 3, vm);
    expect(tensor_matmul(x, x), 0, 1, &scalar);
    expect(tensor_dot(x, x), 0, 1, &scalar);
    tensor_release(y);
    tensor_release(x);
    tensor_release(b);
    tensor_release(a);
}

Test(tensor_matmul, transposed_view)
{
    const int32_t expected[4] = {14, 32, 32, 77};
    tensor_t *a = matrix(2, 3);
    tensor_t *t = tensor_transpose(a, 0, 1);

    expect(tensor_matmul(a, t), 2, 4, expected);
    tensor_release(t);
    tensor_release(a);
}

Test(tensor_matmul, mixed_dtypes)
{
    const float half[3] = {0.5f, 0.5f, 0.5f};
    const uint64_t n = 3;
    tensor_t *x = vector(3);
    tensor_t *h = tensor_from_data(half, sizeof(half), 1, &n, DT_FLOAT32);
    tensor_t *r = tensor_dot(x, h);

    cr_assert_not_null(r, "%s", last_error());
    cr_assert_eq(r->dtype, DT_FLOAT32);
    cr_assert_float_eq(*(const float *)tensor_const_data(r), 3.0f, 1e-6);
    tensor_release(r);
    tensor_release(h);
    tensor_release(x);
}

Test(tensor_matmul, errors)
{
    tensor_t *a = matrix(2, 3);
    tensor_t *x = vector(2);

    cr_assert_null(tensor_matmul(a, a));
    cr_assert_str_eq(last_error(), "tensor_matmul: inner sizes differ (3 and 2)");
    cr_assert_null(tensor_dot(a, x));
    cr_assert_not_null(strstr(last_error(), "tensor_dot: expects 1 dim"));
    cr_assert_null(tensor_matmul(a, NULL));
    cr_assert_null(tensor_dot(NULL, x));
    tensor_release(x);
    tensor_release(a);
}

Test(tensor_matmul, float_and_mixed_dtypes)
{
    const double da[4] = {0.5, 1.5, -2.0, 4.0};
    const int32_t ib[4] = {2, 0, 1, 3};
    const uint64_t shape[2] = {2, 2};
    tensor_t *a = tensor_from_data(da, sizeof(da), 2, shape, DT_FLOAT64);
    tensor_t *b = tensor_from_data(ib, sizeof(ib), 2, shape, DT_INT32);
    tensor_t *c = tensor_matmul(a, b);
    const double expected[4] = {2.5, 4.5, 0.0, 12.0};

    cr_assert_not_null(c, "%s", last_error());
    cr_assert_eq(c->dtype, DT_FLOAT64);
    cr_assert_arr_eq(tensor_const_data(c), expected, sizeof(expected));
    tensor_release(c);
    tensor_release(b);
    tensor_release(a);
}

Test(tensor_matmul, empty_inner_dimension_gives_zeros)
{
    const uint64_t sa[2] = {2, 0};
    const uint64_t sb[2] = {0, 3};
    const int32_t zeros[6] = {0};
    tensor_t *a = tensor_new(2, sa, DT_INT32);
    tensor_t *b = tensor_new(2, sb, DT_INT32);

    cr_assert_not_null(a, "%s", last_error());
    cr_assert_not_null(b, "%s", last_error());
    expect(tensor_matmul(a, b), 2, 6, zeros);
    tensor_release(b);
    tensor_release(a);
}

Test(tensor_matmul, integer_sum_wraps_without_error)
{
    const int64_t big[2] = {INT64_MAX, INT64_MAX};
    const uint64_t n = 2;
    tensor_t *x = tensor_from_data(big, sizeof(big), 1, &n, DT_INT64);
    tensor_t *c = tensor_dot(x, x);
    int64_t got = 0;
    uint64_t expect_wrap = (uint64_t)INT64_MAX * (uint64_t)INT64_MAX * 2;

    cr_assert_not_null(c, "%s", last_error());
    memcpy(&got, tensor_const_data(c), sizeof(got));
    cr_assert_eq((uint64_t)got, expect_wrap);
    tensor_release(c);
    tensor_release(x);
}
