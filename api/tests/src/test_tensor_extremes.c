/*
** EPITECH PROJECT, 2026
** tensor_backend
** File description:
** tensor_maximum, tensor_minimum, tensor_square and tensor_sign unit tests
*/
#include "main.h"
#include <criterion/criterion.h>
#include <math.h>
#include <string.h>

static tensor_t *vec(dtype_t dtype, const void *data, size_t nbytes, uint64_t n)
{
    tensor_t *t = tensor_from_data(data, nbytes, 1, &n, dtype);

    cr_assert_not_null(t, "%s", last_error());
    return t;
}

Test(tensor_extremes, maximum_and_minimum_of_two_int32_vectors)
{
    const int32_t a[4] = {1, 5, -3, 7};
    const int32_t b[4] = {2, 4, -3, 9};
    tensor_t *x = vec(DT_INT32, a, sizeof(a), 4);
    tensor_t *y = vec(DT_INT32, b, sizeof(b), 4);
    tensor_t *hi = tensor_maximum(x, y);
    tensor_t *lo = tensor_minimum(x, y);
    const int32_t *h;
    const int32_t *l;

    cr_assert_not_null(hi, "%s", last_error());
    cr_assert_not_null(lo, "%s", last_error());
    h = storage_data(hi->storage);
    l = storage_data(lo->storage);
    cr_assert_eq(h[0], 2);
    cr_assert_eq(h[1], 5);
    cr_assert_eq(h[2], -3);
    cr_assert_eq(h[3], 9);
    cr_assert_eq(l[0], 1);
    cr_assert_eq(l[1], 4);
    cr_assert_eq(l[2], -3);
    cr_assert_eq(l[3], 7);
    tensor_release(hi);
    tensor_release(lo);
    tensor_release(x);
    tensor_release(y);
}

Test(tensor_extremes, a_nan_wins_in_maximum_and_minimum)
{
    const double a[3] = {NAN, 1.0, 2.0};
    const double b[3] = {1.0, NAN, 3.0};
    tensor_t *x = vec(DT_FLOAT64, a, sizeof(a), 3);
    tensor_t *y = vec(DT_FLOAT64, b, sizeof(b), 3);
    tensor_t *hi = tensor_maximum(x, y);
    tensor_t *lo = tensor_minimum(x, y);
    const double *h = storage_data(hi->storage);
    const double *l = storage_data(lo->storage);

    cr_assert(isnan(h[0]) && isnan(h[1]));
    cr_assert(isnan(l[0]) && isnan(l[1]));
    cr_assert_eq(h[2], 3.0);
    cr_assert_eq(l[2], 2.0);
    tensor_release(hi);
    tensor_release(lo);
    tensor_release(x);
    tensor_release(y);
}

Test(tensor_extremes, maximum_broadcast_and_scalar_variants)
{
    const float a[3] = {-1.0f, 0.5f, 2.0f};
    const float zero = 0.0f;
    uint64_t one = 1;
    tensor_t *x = vec(DT_FLOAT32, a, sizeof(a), 3);
    tensor_t *z = tensor_from_data(&zero, sizeof(zero), 1, &one, DT_FLOAT32);
    tensor_t *r = tensor_maximum_broadcast(x, z);
    const float *d;

    cr_assert_not_null(r, "%s", last_error());
    d = storage_data(r->storage);
    cr_assert_eq(d[0], 0.0f);
    cr_assert_eq(d[1], 0.5f);
    cr_assert_eq(d[2], 2.0f);
    tensor_release(r);
    tensor_release(z);
    tensor_release(x);
}

Test(tensor_extremes, maximum_with_different_sizes_fails)
{
    const int32_t a[3] = {1, 2, 3};
    const int32_t b[2] = {1, 2};
    tensor_t *x = vec(DT_INT32, a, sizeof(a), 3);
    tensor_t *y = vec(DT_INT32, b, sizeof(b), 2);

    cr_assert_null(tensor_maximum(x, y));
    cr_assert_neq(strlen(last_error()), 0);
    tensor_release(x);
    tensor_release(y);
}

Test(tensor_extremes, square_keeps_the_dtype)
{
    const int32_t a[4] = {-3, 0, 2, 5};
    const double f[2] = {1.5, -2.0};
    tensor_t *x = vec(DT_INT32, a, sizeof(a), 4);
    tensor_t *y = vec(DT_FLOAT64, f, sizeof(f), 2);
    tensor_t *sx = tensor_square(x);
    tensor_t *sy = tensor_square(y);
    const int32_t *xd;
    const double *yd;

    cr_assert_not_null(sx, "%s", last_error());
    cr_assert_eq(sx->dtype, DT_INT32);
    cr_assert_eq(sy->dtype, DT_FLOAT64);
    xd = storage_data(sx->storage);
    yd = storage_data(sy->storage);
    cr_assert_eq(xd[0], 9);
    cr_assert_eq(xd[1], 0);
    cr_assert_eq(xd[3], 25);
    cr_assert_eq(yd[0], 2.25);
    cr_assert_eq(yd[1], 4.0);
    tensor_release(sx);
    tensor_release(sy);
    tensor_release(x);
    tensor_release(y);
}

Test(tensor_extremes, sign_of_integers_and_floats)
{
    const int64_t a[4] = {-9, 0, 4, INT64_MIN};
    const double f[5] = {-2.5, 0.0, 3.0, NAN, -INFINITY};
    tensor_t *x = vec(DT_INT64, a, sizeof(a), 4);
    tensor_t *y = vec(DT_FLOAT64, f, sizeof(f), 5);
    tensor_t *sx = tensor_sign(x);
    tensor_t *sy = tensor_sign(y);
    const int64_t *xd = storage_data(sx->storage);
    const double *yd = storage_data(sy->storage);

    cr_assert_eq(sx->dtype, DT_INT64);
    cr_assert_eq(xd[0], -1);
    cr_assert_eq(xd[1], 0);
    cr_assert_eq(xd[2], 1);
    cr_assert_eq(xd[3], -1);
    cr_assert_eq(yd[0], -1.0);
    cr_assert_eq(yd[1], 0.0);
    cr_assert_eq(yd[2], 1.0);
    cr_assert(isnan(yd[3]), "the sign of NaN is NaN");
    cr_assert_eq(yd[4], -1.0);
    tensor_release(sx);
    tensor_release(sy);
    tensor_release(x);
    tensor_release(y);
}

Test(tensor_extremes, null_inputs_are_refused)
{
    cr_assert_null(tensor_square(NULL));
    cr_assert_null(tensor_sign(NULL));
    cr_assert_null(tensor_maximum(NULL, NULL));
    cr_assert_null(tensor_minimum(NULL, NULL));
}
