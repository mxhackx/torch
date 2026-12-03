/*
** EPITECH PROJECT, 2026
** tensor_backend
** File description:
** tensor_add unit tests
*/
#include "main.h"
#include <criterion/criterion.h>

static tensor_t *make(dtype_t dtype, const void *data, size_t nbytes,
    uint64_t rows, uint64_t cols)
{
    const uint64_t shape[2] = {rows, cols};
    tensor_t *t = tensor_from_data(data, nbytes, 2, shape, 2, dtype);

    cr_assert_not_null(t, "%s", last_error());
    return t;
}

Test(tensor_add, int32_values)
{
    const int32_t a[6] = {1, 2, 3, 4, 5, 6};
    const int32_t b[6] = {10, 20, 30, 40, 50, 60};
    tensor_t *x = make(DT_INT32, a, sizeof(a), 2, 3);
    tensor_t *y = make(DT_INT32, b, sizeof(b), 2, 3);
    tensor_t *r = tensor_add(x, y);
    const int32_t *data = NULL;

    cr_assert_not_null(r, "%s", last_error());
    cr_assert_eq(r->dtype, DT_INT32);
    cr_assert(tensor_is_contiguous(r));
    data = storage_data(r->storage);
    for (int i = 0; i < 6; i++)
        cr_assert_eq(data[i], a[i] + b[i]);
    tensor_release(r);
    tensor_release(y);
    tensor_release(x);
}

Test(tensor_add, operands_are_not_modified)
{
    const int32_t a[4] = {1, 2, 3, 4};
    tensor_t *x = make(DT_INT32, a, sizeof(a), 2, 2);
    tensor_t *r = tensor_add(x, x);
    const int32_t *data = storage_data(x->storage);

    cr_assert_not_null(r);
    cr_assert_neq(r->storage, x->storage);
    for (int i = 0; i < 4; i++)
        cr_assert_eq(data[i], a[i]);
    tensor_release(r);
    tensor_release(x);
}

Test(tensor_add, promotes_the_dtype)
{
    const int32_t a[4] = {1, 2, 3, 4};
    const float b[4] = {0.5f, 0.5f, 0.5f, 0.5f};
    tensor_t *x = make(DT_INT32, a, sizeof(a), 2, 2);
    tensor_t *y = make(DT_FLOAT32, b, sizeof(b), 2, 2);
    tensor_t *r = tensor_add(x, y);
    const float *data = NULL;

    cr_assert_not_null(r, "%s", last_error());
    cr_assert_eq(r->dtype, DT_FLOAT32);
    data = storage_data(r->storage);
    cr_assert_eq(data[0], 1.5f);
    cr_assert_eq(data[3], 4.5f);
    tensor_release(r);
    tensor_release(y);
    tensor_release(x);
}

Test(tensor_add, float64_and_int64)
{
    const int64_t a[4] = {1, 2, 3, 4};
    const double b[4] = {0.25, 0.25, 0.25, 0.25};
    tensor_t *x = make(DT_INT64, a, sizeof(a), 2, 2);
    tensor_t *y = make(DT_FLOAT64, b, sizeof(b), 2, 2);
    tensor_t *r = tensor_add(y, x);
    const double *data = storage_data(r->storage);

    cr_assert_eq(r->dtype, DT_FLOAT64);
    cr_assert_eq(data[2], 3.25);
    tensor_release(r);
    tensor_release(y);
    tensor_release(x);
}

Test(tensor_add, uint8_wraps)
{
    const uint8_t a[4] = {250, 1, 0, 1};
    const uint8_t b[4] = {10, 2, 0, 1};
    tensor_t *x = make(DT_UINT8, a, sizeof(a), 2, 2);
    tensor_t *y = make(DT_UINT8, b, sizeof(b), 2, 2);
    tensor_t *r = tensor_add(x, y);
    const uint8_t *data = storage_data(r->storage);

    cr_assert_eq(r->dtype, DT_UINT8);
    cr_assert_eq(data[0], 4);
    cr_assert_eq(data[1], 3);
    tensor_release(r);
    tensor_release(y);
    tensor_release(x);
}

Test(tensor_add, bool_is_a_logical_or)
{
    const uint8_t a[4] = {0, 1, 0, 1};
    const uint8_t b[4] = {0, 0, 1, 1};
    tensor_t *x = make(DT_BOOL, a, sizeof(a), 2, 2);
    tensor_t *y = make(DT_BOOL, b, sizeof(b), 2, 2);
    tensor_t *r = tensor_add(x, y);
    const uint8_t *data = storage_data(r->storage);

    cr_assert_eq(r->dtype, DT_BOOL);
    cr_assert_eq(data[0], 0);
    cr_assert_eq(data[1], 1);
    cr_assert_eq(data[2], 1);
    cr_assert_eq(data[3], 1);
    tensor_release(r);
    tensor_release(y);
    tensor_release(x);
}

Test(tensor_add, int64_overflow_wraps_without_crashing)
{
    const int64_t a[4] = {INT64_MAX, 0, 0, 0};
    const int64_t b[4] = {1, 0, 0, 0};
    tensor_t *x = make(DT_INT64, a, sizeof(a), 2, 2);
    tensor_t *y = make(DT_INT64, b, sizeof(b), 2, 2);
    tensor_t *r = tensor_add(x, y);
    const int64_t *data = storage_data(r->storage);

    cr_assert_eq(data[0], INT64_MIN);
    tensor_release(r);
    tensor_release(y);
    tensor_release(x);
}

Test(tensor_add, non_contiguous_operand)
{
    const int32_t a[6] = {0, 1, 2, 3, 4, 5};
    const int32_t b[6] = {100, 100, 100, 100, 100, 100};
    tensor_t *base = make(DT_INT32, a, sizeof(a), 2, 3);
    const uint64_t shape[2] = {3, 2};
    const uint64_t strides[2] = {1, 3};
    tensor_t *t = tensor_view(base, 2, shape, 2, strides, 0);
    tensor_t *y = make(DT_INT32, b, sizeof(b), 3, 2);
    tensor_t *r = tensor_add(t, y);
    const int32_t expected[6] = {100, 103, 101, 104, 102, 105};
    const int32_t *data = storage_data(r->storage);

    cr_assert_not_null(r, "%s", last_error());
    for (int i = 0; i < 6; i++)
        cr_assert_eq(data[i], expected[i], "element %d", i);
    tensor_release(r);
    tensor_release(y);
    tensor_release(t);
    tensor_release(base);
}

Test(tensor_add, scalar_and_empty)
{
    const double a = 1.5;
    const double b = 2.0;
    const uint64_t empty[1] = {0};
    tensor_t *x = tensor_full(0, NULL, 0, DT_FLOAT64, &a);
    tensor_t *y = tensor_full(0, NULL, 0, DT_FLOAT64, &b);
    tensor_t *r = tensor_add(x, y);
    tensor_t *e = tensor_new(1, empty, 1, DT_INT32);
    tensor_t *re = tensor_add(e, e);
    double out = 0;

    cr_assert(tensor_get(r, NULL, 0, &out));
    cr_assert_eq(out, 3.5);
    cr_assert_not_null(re, "%s", last_error());
    cr_assert_eq(tensor_numel(re), 0);
    tensor_release(re);
    tensor_release(e);
    tensor_release(r);
    tensor_release(y);
    tensor_release(x);
}

Test(tensor_add, errors)
{
    const int32_t a[6] = {0};
    tensor_t *x = make(DT_INT32, a, sizeof(a), 2, 3);
    tensor_t *y = make(DT_INT32, a, sizeof(a), 3, 2);
    tensor_t *z = tensor_zeros(1, (uint64_t[1]){6}, 1, DT_INT32);

    cr_assert_null(tensor_add(NULL, x));
    cr_assert_null(tensor_add(x, NULL));
    cr_assert_str_eq(last_error(), "tensor_add: a or b is not valid");
    cr_assert_null(tensor_add(x, y));
    cr_assert_str_eq(last_error(),
        "tensor_add: shape mismatch (ndim 2 and 2, or different sizes)");
    cr_assert_null(tensor_add(x, z));
    tensor_release(z);
    tensor_release(y);
    tensor_release(x);
}
