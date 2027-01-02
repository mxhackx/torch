/*
** EPITECH PROJECT, 2026
** tensor_backend
** File description:
** linalg_vander unit tests
*/
#include "main.h"
#include "../../src/linalg/include/proto.h"
#include <criterion/criterion.h>
#include <string.h>

static void check(const tensor_t *d, uint8_t ndim, const uint64_t *shape,
    const double *expected, size_t count)
{
    const double *data = NULL;

    cr_assert_not_null(d, "%s", last_error());
    cr_assert_eq(tensor_dtype(d), DT_FLOAT64);
    cr_assert_eq(tensor_ndim(d), ndim);
    for (uint8_t i = 0; i < ndim; i++)
        cr_assert_eq(tensor_shape(d)[i], shape[i], "dim %u", i);
    data = tensor_const_data(d);
    for (size_t i = 0; i < count; i++)
        cr_assert_float_eq(data[i], expected[i], 1e-12, "element %zu", i);
}

static tensor_t *make(const double *vals, size_t count, uint8_t ndim, const uint64_t *shape)
{
    tensor_t *t = tensor_from_data(vals, count * sizeof(double), ndim, shape, DT_FLOAT64);

    cr_assert_not_null(t, "%s", last_error());
    return t;
}

Test(linalg_vander, increasing_matches_numpy)
{
    const uint64_t s[1] = {3};
    const uint64_t out[2] = {3, 4};
    const double x[3] = {2, 3, 5};
    const double e[12] = {1, 2, 4, 8, 1, 3, 9, 27, 1, 5, 25, 125};
    tensor_t *v = make(x, 3, 1, s);
    tensor_t *r = linalg_vander(v, 4, true);

    check(r, 2, out, e, 12);
    tensor_release(r);
    tensor_release(v);
}

Test(linalg_vander, decreasing_matches_numpy)
{
    const uint64_t s[1] = {3};
    const uint64_t out[2] = {3, 4};
    const double x[3] = {2, 3, 5};
    const double e[12] = {8, 4, 2, 1, 27, 9, 3, 1, 125, 25, 5, 1};
    tensor_t *v = make(x, 3, 1, s);
    tensor_t *r = linalg_vander(v, 4, false);

    check(r, 2, out, e, 12);
    tensor_release(r);
    tensor_release(v);
}

Test(linalg_vander, batch)
{
    const uint64_t s[2] = {2, 2};
    const uint64_t out[3] = {2, 2, 3};
    const double x[4] = {2, 3, 4, 5};
    const double e[12] = {1, 2, 4, 1, 3, 9, 1, 4, 16, 1, 5, 25};
    tensor_t *v = make(x, 4, 2, s);
    tensor_t *r = linalg_vander(v, 3, true);

    check(r, 3, out, e, 12);
    tensor_release(r);
    tensor_release(v);
}

Test(linalg_vander, not_contiguous_input)
{
    const uint64_t s[2] = {2, 3};
    const uint64_t out[3] = {3, 2, 3};
    const double x[6] = {0, 1, 2, 3, 4, 5};
    const double e[18] = {1, 0, 0, 1, 3, 9, 1, 1, 1, 1, 4, 16, 1, 2, 4, 1, 5, 25};
    tensor_t *m = make(x, 6, 2, s);
    tensor_t *v = tensor_transpose(m, 0, 1);
    tensor_t *r = linalg_vander(v, 3, true);

    check(r, 3, out, e, 18);
    tensor_release(r);
    tensor_release(v);
    tensor_release(m);
}

Test(linalg_vander, float32_keeps_dtype)
{
    const uint64_t s[1] = {3};
    const float x[3] = {0.5f, -2.0f, 1.5f};
    const double e[9] = {1, 0.5, 0.25, 1, -2, 4, 1, 1.5, 2.25};
    tensor_t *v = tensor_from_data(x, sizeof(x), 1, s, DT_FLOAT32);
    tensor_t *r = linalg_vander(v, 3, true);
    const float *d = tensor_const_data(r);

    cr_assert_not_null(r, "%s", last_error());
    cr_assert_eq(tensor_dtype(r), DT_FLOAT32);
    for (int i = 0; i < 9; i++)
        cr_assert_float_eq(d[i], (float)e[i], 1e-6, "element %d", i);
    tensor_release(r);
    tensor_release(v);
}

Test(linalg_vander, int64_is_exact)
{
    const uint64_t s[1] = {4};
    const int64_t x[4] = {-2, 0, 3, 7};
    const int64_t e[20] = {1, -2, 4, -8, 16, 1, 0, 0, 0, 0, 1, 3, 9, 27, 81, 1, 7, 49, 343, 2401};
    tensor_t *v = tensor_from_data(x, sizeof(x), 1, s, DT_INT64);
    tensor_t *r = linalg_vander(v, 5, true);
    const int64_t *d = tensor_const_data(r);

    cr_assert_not_null(r, "%s", last_error());
    cr_assert_eq(tensor_dtype(r), DT_INT64);
    for (int i = 0; i < 20; i++)
        cr_assert_eq(d[i], e[i], "element %d", i);
    tensor_release(r);
    tensor_release(v);
}

Test(linalg_vander, zero_columns_and_empty_vector)
{
    const uint64_t s[1] = {3};
    const uint64_t z[1] = {0};
    const double x[3] = {1, 2, 3};
    tensor_t *v = make(x, 3, 1, s);
    tensor_t *r = linalg_vander(v, 0, true);
    tensor_t *e = make(x, 0, 1, z);
    tensor_t *re = linalg_vander(e, 3, true);

    cr_assert_not_null(r, "%s", last_error());
    cr_assert_eq(tensor_ndim(r), 2);
    cr_assert_eq(tensor_shape(r)[0], 3);
    cr_assert_eq(tensor_shape(r)[1], 0);
    cr_assert_not_null(re, "%s", last_error());
    cr_assert_eq(tensor_numel(re), 0);
    tensor_release(re);
    tensor_release(e);
    tensor_release(r);
    tensor_release(v);
}

Test(linalg_vander, input_is_unchanged)
{
    const uint64_t s[1] = {2};
    const double x[2] = {2, 3};
    tensor_t *v = make(x, 2, 1, s);
    tensor_t *r = linalg_vander(v, 3, true);
    const double *d = tensor_const_data(v);

    cr_assert_not_null(r, "%s", last_error());
    cr_assert_float_eq(d[0], 2, 0.0);
    cr_assert_float_eq(d[1], 3, 0.0);
    tensor_release(r);
    tensor_release(v);
}

Test(linalg_vander, errors)
{
    tensor_t *scalar = tensor_zeros(0, NULL, DT_FLOAT64);
    tensor_t *big = NULL;
    uint64_t ones[MAX_NDIM];

    for (int i = 0; i < MAX_NDIM; i++)
        ones[i] = 1;
    big = tensor_zeros(MAX_NDIM, ones, DT_FLOAT64);
    cr_assert_null(linalg_vander(NULL, 3, true));
    cr_assert_not_null(strstr(last_error(), "linalg_vander"));
    if (scalar){
        cr_assert_null(linalg_vander(scalar, 3, true));
        cr_assert_not_null(strstr(last_error(), "linalg_vander: ndim"));
        tensor_release(scalar);
    }
    cr_assert_not_null(big, "%s", last_error());
    cr_assert_null(linalg_vander(big, 3, true));
    cr_assert_not_null(strstr(last_error(), "MAX_NDIM"));
    tensor_release(big);
}
