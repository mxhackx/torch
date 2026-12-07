/*
** EPITECH PROJECT, 2026
** tensor_backend
** File description:
** tensor comparison unit tests
*/
#include "main.h"
#include <criterion/criterion.h>
#include <math.h>
#include <string.h>

typedef tensor_t *(*compare_t)(const tensor_t *, const tensor_t *);

static const compare_t ops[6] = {tensor_equal, tensor_not_equal,
    tensor_greater, tensor_less, tensor_greater_equal, tensor_less_equal};

static tensor_t *make(dtype_t dtype, const void *data, size_t nbytes,
    uint64_t n)
{
    const uint64_t shape[1] = {n};
    tensor_t *t = tensor_from_data(data, nbytes, 1, shape, 1, dtype);

    cr_assert_not_null(t, "%s", last_error());
    return t;
}

static void check(compare_t op, const tensor_t *a, const tensor_t *b,
    const uint8_t *expected, size_t n)
{
    tensor_t *r = op(a, b);

    cr_assert_not_null(r, "%s", last_error());
    cr_assert_eq(r->dtype, DT_BOOL);
    cr_assert_eq(tensor_numel(r), n);
    cr_assert_arr_eq(tensor_const_data(r), expected, n);
    tensor_release(r);
}

Test(tensor_compare, all_six_on_int32)
{
    const int32_t x[3] = {1, 2, 3};
    const int32_t y[3] = {2, 2, 2};
    const uint8_t expected[6][3] = {{0, 1, 0}, {1, 0, 1}, {0, 0, 1},
        {1, 0, 0}, {0, 1, 1}, {1, 1, 0}};
    tensor_t *a = make(DT_INT32, x, sizeof(x), 3);
    tensor_t *b = make(DT_INT32, y, sizeof(y), 3);

    for (int i = 0; i < 6; i++)
        check(ops[i], a, b, expected[i], 3);
    tensor_release(b);
    tensor_release(a);
}

Test(tensor_compare, mixed_dtypes)
{
    const uint8_t x[3] = {1, 2, 200};
    const double y[3] = {1.5, 2.0, -1.0};
    const uint8_t less[3] = {1, 0, 0};
    const uint8_t equal[3] = {0, 1, 0};
    tensor_t *a = make(DT_UINT8, x, sizeof(x), 3);
    tensor_t *b = make(DT_FLOAT64, y, sizeof(y), 3);

    check(tensor_less, a, b, less, 3);
    check(tensor_equal, a, b, equal, 3);
    tensor_release(b);
    tensor_release(a);
}

Test(tensor_compare, int64_keeps_full_precision)
{
    const int64_t x[2] = {9007199254740993LL, INT64_MIN};
    const int64_t y[2] = {9007199254740992LL, INT64_MAX};
    const uint8_t greater[2] = {1, 0};
    tensor_t *a = make(DT_INT64, x, sizeof(x), 2);
    tensor_t *b = make(DT_INT64, y, sizeof(y), 2);

    check(tensor_greater, a, b, greater, 2);
    tensor_release(b);
    tensor_release(a);
}

Test(tensor_compare, nan_is_only_not_equal)
{
    const float x[2] = {NAN, NAN};
    const float y[2] = {NAN, 1.0f};
    const uint8_t no[2] = {0, 0};
    const uint8_t yes[2] = {1, 1};
    tensor_t *a = make(DT_FLOAT32, x, sizeof(x), 2);
    tensor_t *b = make(DT_FLOAT32, y, sizeof(y), 2);

    for (int i = 0; i < 6; i++)
        check(ops[i], a, b, ops[i] == tensor_not_equal ? yes : no, 2);
    tensor_release(b);
    tensor_release(a);
}

Test(tensor_compare, non_contiguous_view)
{
    const int32_t x[6] = {1, 2, 3, 4, 5, 6};
    const int32_t y[6] = {1, 4, 2, 5, 3, 6};
    const uint64_t shape[2] = {3, 2};
    const uint64_t wide[2] = {2, 3};
    const uint64_t strides[2] = {1, 3};
    const uint8_t yes[6] = {1, 1, 1, 1, 1, 1};
    tensor_t *base = tensor_from_data(x, sizeof(x), 2, wide, 2, DT_INT32);
    tensor_t *a = tensor_view(base, 2, shape, 2, strides, 0);
    tensor_t *b = tensor_from_data(y, sizeof(y), 2, shape, 2, DT_INT32);

    cr_assert_not_null(a, "%s", last_error());
    check(tensor_equal, a, b, yes, 6);
    tensor_release(b);
    tensor_release(a);
    tensor_release(base);
}

Test(tensor_compare, empty_tensors)
{
    const uint64_t shape[1] = {0};
    tensor_t *a = tensor_empty(1, shape, 1, DT_INT32);
    tensor_t *r = tensor_equal(a, a);

    cr_assert_not_null(r, "%s", last_error());
    cr_assert_eq(tensor_numel(r), 0);
    tensor_release(r);
    tensor_release(a);
}

Test(tensor_compare, errors_name_the_caller)
{
    const int32_t x[3] = {1, 2, 3};
    tensor_t *a = make(DT_INT32, x, sizeof(x), 3);
    tensor_t *b = make(DT_INT32, x, 2 * sizeof(*x), 2);

    cr_assert_null(tensor_less(a, b));
    cr_assert_not_null(strstr(last_error(), "tensor_less: shape mismatch"));
    cr_assert_null(tensor_greater_equal(a, NULL));
    cr_assert_not_null(strstr(last_error(), "tensor_greater_equal:"));
    cr_assert_null(tensor_equal(NULL, a));
    cr_assert_not_null(strstr(last_error(), "tensor_equal:"));
    tensor_release(b);
    tensor_release(a);
}

Test(tensor_compare, scalars)
{
    const int32_t x = 3;
    const float y = 3.5f;
    const uint8_t yes = 1;
    tensor_t *a = tensor_from_data(&x, sizeof(x), 0, NULL, 0, DT_INT32);
    tensor_t *b = tensor_from_data(&y, sizeof(y), 0, NULL, 0, DT_FLOAT32);

    cr_assert_not_null(a, "%s", last_error());
    cr_assert_not_null(b, "%s", last_error());
    check(tensor_less, a, b, &yes, 1);
    tensor_release(b);
    tensor_release(a);
}
