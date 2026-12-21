/*
** EPITECH PROJECT, 2026
** tensor_backend
** File description:
** broadcasting, contiguous, cast and allclose unit tests
*/
#include "main.h"
#include <criterion/criterion.h>
#include <math.h>
#include <string.h>

static const uint64_t column[2] = {2, 1};
static const int32_t pair[2] = {10, 20};

static tensor_t *make(void)
{
    return tensor_from_data(pair, sizeof(pair), 2, column, 2, DT_INT32);
}

Test(tensor_broadcast, shape_rules)
{
    const uint64_t a[2] = {2, 1};
    const uint64_t b[3] = {4, 1, 3};
    const uint64_t bad[1] = {3};
    const uint64_t two[1] = {2};
    uint64_t out[MAX_NDIM];
    uint8_t ndim = 0;

    cr_assert(tensor_broadcast_shape(2, a, 3, b, &ndim, out), "%s",
        last_error());
    cr_assert_eq(ndim, 3);
    cr_assert_eq(out[0], 4);
    cr_assert_eq(out[1], 2);
    cr_assert_eq(out[2], 3);
    cr_assert_not(tensor_broadcast_shape(1, bad, 1, two, &ndim, out));
    cr_assert_not_null(strstr(last_error(), "tensor_broadcast_shape:"));
    cr_assert_not(tensor_broadcast_shape(1, bad, 1, two, NULL, out));
}

Test(tensor_broadcast, expand_shares_and_repeats)
{
    const uint64_t shape[2] = {(uint64_t)-1, 3};
    const int32_t expected[6] = {10, 10, 10, 20, 20, 20};
    tensor_t *t = make();
    tensor_t *e = tensor_expand(t, 2, shape);
    tensor_t *c = tensor_contiguous(e);

    cr_assert_not_null(e, "%s", last_error());
    cr_assert(tensor_same_storage(t, e));
    cr_assert_not(tensor_same_storage(e, c));
    cr_assert_arr_eq(tensor_const_data(c), expected, sizeof(expected));
    tensor_release(c);
    tensor_release(e);
    tensor_release(t);
}

Test(tensor_broadcast, two_operands)
{
    const uint64_t row[1] = {3};
    const int32_t v[3] = {1, 2, 3};
    const int32_t expected[6] = {11, 12, 13, 21, 22, 23};
    tensor_t *a = make();
    tensor_t *b = tensor_from_data(v, sizeof(v), 1, row, 1, DT_INT32);
    tensor_t *x = NULL;
    tensor_t *y = NULL;
    tensor_t *sum = NULL;

    cr_assert(tensor_broadcast(a, b, &x, &y), "%s", last_error());
    sum = tensor_add(x, y);
    cr_assert_not_null(sum, "%s", last_error());
    cr_assert_arr_eq(tensor_const_data(sum), expected, sizeof(expected));
    tensor_release(sum);
    tensor_release(y);
    tensor_release(x);
    tensor_release(b);
    tensor_release(a);
}

Test(tensor_broadcast, errors)
{
    const uint64_t bad[2] = {3, 3};
    const uint64_t shorter[1] = {2};
    tensor_t *t = make();
    tensor_t *x = NULL;

    cr_assert_null(tensor_expand(t, 2, bad));
    cr_assert_not_null(strstr(last_error(), "tensor_expand:"));
    cr_assert_null(tensor_broadcast_to(t, 1, shorter));
    cr_assert_not_null(strstr(last_error(), "tensor_broadcast_to:"));
    cr_assert_not(tensor_broadcast(t, NULL, &x, &x));
    cr_assert_str_eq(last_error(), "tensor_broadcast: tensor is NULL");
    cr_assert_not(tensor_broadcast(t, t, NULL, &x));
    cr_assert_str_eq(last_error(), "tensor_broadcast: output pointer is NULL");
    tensor_release(t);
}

Test(tensor_convert, make_contiguous)
{
    const int32_t v[4] = {1, 2, 3, 4};
    const int32_t expected[4] = {1, 3, 2, 4};
    const uint64_t shape[2] = {2, 2};
    tensor_t *t = tensor_from_data(v, sizeof(v), 2, shape, 2, DT_INT32);
    tensor_t *view = tensor_transpose(t, 0, 1);
    tensor_t *same = tensor_contiguous(t);

    cr_assert(tensor_same_storage(t, same));
    cr_assert(tensor_make_contiguous(view), "%s", last_error());
    cr_assert(tensor_is_contiguous(view));
    cr_assert_not(tensor_same_storage(t, view));
    cr_assert_arr_eq(tensor_const_data(view), expected, sizeof(expected));
    cr_assert_not(tensor_make_contiguous(NULL));
    cr_assert_null(tensor_contiguous(NULL));
    tensor_release(same);
    tensor_release(view);
    tensor_release(t);
}

Test(tensor_convert, cast_from_float)
{
    const double v[5] = {-2.7, 0.5, NAN, 1e300, 0.0};
    const uint64_t shape[1] = {5};
    const int64_t ints[5] = {-2, 0, 0, INT64_MAX, 0};
    const uint8_t bools[5] = {1, 1, 1, 1, 0};
    tensor_t *t = tensor_from_data(v, sizeof(v), 1, shape, 1, DT_FLOAT64);
    tensor_t *i = tensor_cast(t, DT_INT64);
    tensor_t *b = tensor_cast(t, DT_BOOL);

    cr_assert_not_null(i, "%s", last_error());
    cr_assert_arr_eq(tensor_const_data(i), ints, sizeof(ints));
    cr_assert_arr_eq(tensor_const_data(b), bools, sizeof(bools));
    cr_assert_null(tensor_cast(t, DT_COUNT));
    cr_assert_not_null(strstr(last_error(), "tensor_cast:"));
    tensor_release(b);
    tensor_release(i);
    tensor_release(t);
}

Test(tensor_convert, allclose)
{
    const double v[3] = {1.0, INFINITY, -4.0};
    const double w[3] = {1.0005, INFINITY, -4.0};
    const double n[3] = {NAN, INFINITY, -4.0};
    const uint64_t shape[1] = {3};
    tensor_t *a = tensor_from_data(v, sizeof(v), 1, shape, 1, DT_FLOAT64);
    tensor_t *b = tensor_from_data(w, sizeof(w), 1, shape, 1, DT_FLOAT64);
    tensor_t *c = tensor_from_data(n, sizeof(n), 1, shape, 1, DT_FLOAT64);

    cr_assert(tensor_allclose(a, b, 0.0, 1e-3));
    cr_assert(tensor_allclose(a, b, 1e-3, 0.0));
    cr_assert_not(tensor_allclose(a, b, 0.0, 1e-5));
    cr_assert_not(tensor_allclose(c, c, 1.0, 1.0));
    cr_assert_not(tensor_allclose(a, b, -1.0, 0.0));
    cr_assert_not_null(strstr(last_error(), "tensor_allclose:"));
    tensor_release(c);
    tensor_release(b);
    tensor_release(a);
}
