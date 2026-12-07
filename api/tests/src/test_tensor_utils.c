/*
** EPITECH PROJECT, 2026
** tensor_backend
** File description:
** tensor utility functions unit tests
*/
#include "main.h"
#include <criterion/criterion.h>
#include <criterion/redirect.h>
#include <math.h>
#include <string.h>

static const uint64_t square[2] = {2, 2};
static const int32_t values[4] = {1, 2, 3, 4};

static tensor_t *make(void)
{
    tensor_t *t = tensor_from_data(values, sizeof(values), 2, square, 2,
        DT_INT32);

    cr_assert_not_null(t, "%s", last_error());
    return t;
}

static tensor_t *row(const tensor_t *t, size_t offset)
{
    const uint64_t shape[1] = {2};
    const uint64_t strides[1] = {1};
    tensor_t *v = tensor_view(t, 1, shape, 1, strides, offset);

    cr_assert_not_null(v, "%s", last_error());
    return v;
}

Test(tensor_utils, zero_only_touches_the_view)
{
    const int32_t expected[4] = {1, 2, 0, 0};
    tensor_t *t = make();
    tensor_t *v = row(t, 2);

    cr_assert(tensor_zero(v), "%s", last_error());
    cr_assert_arr_eq(tensor_const_data(t), expected, sizeof(expected));
    tensor_release(v);
    tensor_release(t);
}

Test(tensor_utils, storage_relations)
{
    tensor_t *t = make();
    tensor_t *other = make();
    tensor_t *first = row(t, 0);
    tensor_t *last = row(t, 2);

    cr_assert_eq(tensor_storage_offset(last), 2);
    cr_assert_not(tensor_is_view(t));
    cr_assert(tensor_is_view(first));
    cr_assert(tensor_is_view(last));
    cr_assert(tensor_same_storage(first, last));
    cr_assert_not(tensor_same_storage(t, other));
    cr_assert_not(tensor_aliases(first, last));
    cr_assert(tensor_aliases(t, last));
    cr_assert_not(tensor_aliases(t, other));
    tensor_release(last);
    tensor_release(first);
    tensor_release(other);
    tensor_release(t);
}

Test(tensor_utils, swap_exchanges_contents)
{
    const uint64_t shape[1] = {3};
    tensor_t *a = make();
    tensor_t *b = tensor_zeros(1, shape, 1, DT_FLOAT32);

    tensor_swap(a, b);
    cr_assert_eq(a->dtype, DT_FLOAT32);
    cr_assert_eq(tensor_numel(a), 3);
    cr_assert_eq(b->dtype, DT_INT32);
    cr_assert_arr_eq(tensor_const_data(b), values, sizeof(values));
    tensor_swap(a, NULL);
    cr_assert_str_eq(last_error(), "tensor_swap: a or b is not valid");
    cr_assert_eq(a->dtype, DT_FLOAT32);
    tensor_release(b);
    tensor_release(a);
}

Test(tensor_utils, equal_exact)
{
    const float nan_values[2] = {NAN, 1.0f};
    const uint64_t shape[1] = {2};
    const uint64_t flat[1] = {4};
    tensor_t *a = make();
    tensor_t *b = make();
    tensor_t *c = tensor_from_data(values, sizeof(values), 1, flat, 1,
        DT_INT32);
    tensor_t *d = tensor_zeros(2, square, 2, DT_INT64);
    tensor_t *n = tensor_from_data(nan_values, sizeof(nan_values), 1, shape,
        1, DT_FLOAT32);

    cr_assert(tensor_equal_exact(a, b));
    cr_assert_not(tensor_equal_exact(a, c));
    cr_assert_not(tensor_equal_exact(a, d));
    cr_assert_not(tensor_equal_exact(n, n));
    cr_assert(tensor_zero(b));
    cr_assert_not(tensor_equal_exact(a, b));
    tensor_release(n);
    tensor_release(d);
    tensor_release(c);
    tensor_release(b);
    tensor_release(a);
}

Test(tensor_utils, print_nested, .init = cr_redirect_stdout)
{
    const uint8_t flags[2] = {1, 0};
    const uint64_t shape[1] = {2};
    const uint64_t none[1] = {0};
    const double scalar = -2.5;
    tensor_t *a = make();
    tensor_t *b = tensor_from_data(flags, sizeof(flags), 1, shape, 1, DT_BOOL);
    tensor_t *c = tensor_from_data(&scalar, sizeof(scalar), 0, NULL, 0,
        DT_FLOAT64);
    tensor_t *d = tensor_empty(1, none, 1, DT_UINT8);

    tensor_print(a);
    tensor_print(b);
    tensor_print(c);
    tensor_print(d);
    fflush(stdout);
    cr_assert_stdout_eq_str("tensor([[1, 2], [3, 4]], dtype=int32)\n"
        "tensor([true, false], dtype=bool)\n"
        "tensor(-2.5, dtype=float64)\n"
        "tensor([], dtype=uint8)\n");
    tensor_release(d);
    tensor_release(c);
    tensor_release(b);
    tensor_release(a);
}

Test(tensor_utils, invalid_arguments)
{
    tensor_t *a = make();

    cr_assert_not(tensor_zero(NULL));
    cr_assert_str_eq(last_error(), "tensor_zero: tensor is not valid");
    cr_assert_eq(tensor_storage_offset(NULL), -1);
    cr_assert_not(tensor_is_view(NULL));
    cr_assert_not(tensor_same_storage(a, NULL));
    cr_assert_not(tensor_aliases(NULL, a));
    cr_assert_str_eq(last_error(), "tensor_aliases: a or b is not valid");
    cr_assert_not(tensor_equal_exact(a, NULL));
    tensor_print(NULL);
    cr_assert_str_eq(last_error(), "tensor_print: tensor is not valid");
    tensor_release(a);
}
