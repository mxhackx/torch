/*
** EPITECH PROJECT, 2026
** tensor_backend
** File description:
** linalg_outer unit tests
*/
#include "main.h"
#include "../../src/linalg/include/proto.h"
#include <criterion/criterion.h>
#include <string.h>

static tensor_t *make(const double *vals, size_t count, uint8_t ndim, const uint64_t *shape)
{
    tensor_t *t = tensor_from_data(vals, count * sizeof(double), ndim, shape, DT_FLOAT64);

    cr_assert_not_null(t, "%s", last_error());
    return t;
}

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

Test(linalg_outer, vectors_match_numpy)
{
    const uint64_t sa[1] = {3};
    const uint64_t sb[1] = {2};
    const uint64_t out[2] = {3, 2};
    const double x[3] = {1, 2, 3};
    const double y[2] = {10, 20};
    const double e[6] = {10, 20, 20, 40, 30, 60};
    tensor_t *a = make(x, 3, 1, sa);
    tensor_t *b = make(y, 2, 1, sb);
    tensor_t *r = linalg_outer(a, b);

    check(r, 2, out, e, 6);
    tensor_release(r);
    tensor_release(b);
    tensor_release(a);
}

Test(linalg_outer, batch_of_vectors)
{
    const uint64_t sa[2] = {2, 3};
    const uint64_t sb[2] = {2, 2};
    const uint64_t out[3] = {2, 3, 2};
    const double x[6] = {1, 2, 3, 4, 5, 6};
    const double y[4] = {1, 2, 3, 4};
    const double e[12] = {1, 2, 2, 4, 3, 6, 12, 16, 15, 20, 18, 24};
    tensor_t *a = make(x, 6, 2, sa);
    tensor_t *b = make(y, 4, 2, sb);
    tensor_t *r = linalg_outer(a, b);

    check(r, 3, out, e, 12);
    tensor_release(r);
    tensor_release(b);
    tensor_release(a);
}

Test(linalg_outer, batch_of_two_dimensions)
{
    const uint64_t sa[3] = {2, 2, 3};
    const uint64_t sb[3] = {2, 2, 2};
    const uint64_t out[4] = {2, 2, 3, 2};
    double x[12];
    double y[8];
    const double e[24] = {1, 2, 2, 4, 3, 6, 12, 16, 15, 20, 18, 24, 35, 42, 40, 48, 45, 54, 70, 80, 77, 88, 84, 96};
    tensor_t *a = NULL;
    tensor_t *b = NULL;
    tensor_t *r = NULL;

    for (int i = 0; i < 12; i++)
        x[i] = i + 1;
    for (int i = 0; i < 8; i++)
        y[i] = i + 1;
    a = make(x, 12, 3, sa);
    b = make(y, 8, 3, sb);
    r = linalg_outer(a, b);
    check(r, 4, out, e, 24);
    tensor_release(r);
    tensor_release(b);
    tensor_release(a);
}

Test(linalg_outer, dtypes_are_promoted)
{
    const uint64_t sa[1] = {3};
    const uint64_t sb[1] = {2};
    const int32_t x[3] = {1, 2, 3};
    const double y[2] = {0.5, -2.0};
    const double e[6] = {0.5, -2, 1, -4, 1.5, -6};
    tensor_t *a = tensor_from_data(x, sizeof(x), 1, sa, DT_INT32);
    tensor_t *b = tensor_from_data(y, sizeof(y), 1, sb, DT_FLOAT64);
    tensor_t *r = linalg_outer(a, b);
    const double *d = tensor_const_data(r);

    cr_assert_not_null(r, "%s", last_error());
    cr_assert_eq(tensor_dtype(r), DT_FLOAT64);
    for (int i = 0; i < 6; i++)
        cr_assert_float_eq(d[i], e[i], 1e-12, "element %d", i);
    tensor_release(r);
    tensor_release(b);
    tensor_release(a);
}

Test(linalg_outer, int64_is_exact)
{
    const uint64_t sa[1] = {2};
    const uint64_t sb[1] = {3};
    const int64_t x[2] = {3000000000LL, -7};
    const int64_t y[3] = {4, 5, 6};
    const int64_t e[6] = {12000000000, 15000000000, 18000000000, -28, -35, -42};
    tensor_t *a = tensor_from_data(x, sizeof(x), 1, sa, DT_INT64);
    tensor_t *b = tensor_from_data(y, sizeof(y), 1, sb, DT_INT64);
    tensor_t *r = linalg_outer(a, b);
    const int64_t *d = tensor_const_data(r);

    cr_assert_not_null(r, "%s", last_error());
    cr_assert_eq(tensor_dtype(r), DT_INT64);
    for (int i = 0; i < 6; i++)
        cr_assert_eq(d[i], e[i], "element %d", i);
    tensor_release(r);
    tensor_release(b);
    tensor_release(a);
}

Test(linalg_outer, not_contiguous_input)
{
    const uint64_t sm[2] = {3, 2};
    const uint64_t sb[2] = {2, 2};
    const uint64_t out[3] = {2, 3, 2};
    const double x[6] = {0, 1, 2, 3, 4, 5};
    const double y[4] = {1, 2, 3, 4};
    const double e[12] = {0, 0, 2, 4, 4, 8, 3, 4, 9, 12, 15, 20};
    tensor_t *m = make(x, 6, 2, sm);
    tensor_t *a = tensor_transpose(m, 0, 1);
    tensor_t *b = make(y, 4, 2, sb);
    tensor_t *r = linalg_outer(a, b);

    check(r, 3, out, e, 12);
    tensor_release(r);
    tensor_release(b);
    tensor_release(a);
    tensor_release(m);
}

Test(linalg_outer, empty_operands)
{
    const uint64_t s3[1] = {3};
    const uint64_t s0[1] = {0};
    const double x[3] = {1, 2, 3};
    tensor_t *a = make(x, 3, 1, s3);
    tensor_t *z = make(x, 0, 1, s0);
    tensor_t *r1 = linalg_outer(a, z);
    tensor_t *r2 = linalg_outer(z, a);

    cr_assert_not_null(r1, "%s", last_error());
    cr_assert_eq(tensor_shape(r1)[0], 3);
    cr_assert_eq(tensor_shape(r1)[1], 0);
    cr_assert_not_null(r2, "%s", last_error());
    cr_assert_eq(tensor_shape(r2)[0], 0);
    cr_assert_eq(tensor_shape(r2)[1], 3);
    tensor_release(r2);
    tensor_release(r1);
    tensor_release(z);
    tensor_release(a);
}

Test(linalg_outer, inputs_are_unchanged)
{
    const uint64_t s[1] = {2};
    const double x[2] = {2, 3};
    tensor_t *a = make(x, 2, 1, s);
    tensor_t *b = make(x, 2, 1, s);
    tensor_t *r = linalg_outer(a, b);
    const double *d = tensor_const_data(a);

    cr_assert_not_null(r, "%s", last_error());
    cr_assert_float_eq(d[0], 2, 0.0);
    cr_assert_float_eq(d[1], 3, 0.0);
    tensor_release(r);
    tensor_release(b);
    tensor_release(a);
}

Test(linalg_outer, errors)
{
    const uint64_t s2[2] = {2, 2};
    const uint64_t s3[2] = {3, 2};
    const uint64_t s1[1] = {2};
    const double x[6] = {1, 2, 3, 4, 5, 6};
    tensor_t *a = make(x, 4, 2, s2);
    tensor_t *b = make(x, 6, 2, s3);
    tensor_t *v = make(x, 2, 1, s1);
    tensor_t *scalar = tensor_zeros(0, NULL, DT_FLOAT64);
    uint64_t ones[MAX_NDIM];
    tensor_t *big = NULL;

    cr_assert_null(linalg_outer(NULL, v));
    cr_assert_not_null(strstr(last_error(), "linalg_outer"));
    cr_assert_null(linalg_outer(a, b));
    cr_assert_not_null(strstr(last_error(), "batch shape"));
    cr_assert_null(linalg_outer(a, v));
    cr_assert_not_null(strstr(last_error(), "batch shape"));
    if (scalar){
        cr_assert_null(linalg_outer(scalar, scalar));
        cr_assert_not_null(strstr(last_error(), "linalg_outer: ndim"));
        tensor_release(scalar);
    }
    for (int i = 0; i < MAX_NDIM; i++)
        ones[i] = 1;
    big = tensor_zeros(MAX_NDIM, ones, DT_FLOAT64);
    cr_assert_not_null(big, "%s", last_error());
    cr_assert_null(linalg_outer(big, big));
    cr_assert_not_null(strstr(last_error(), "MAX_NDIM"));
    tensor_release(big);
    tensor_release(v);
    tensor_release(b);
    tensor_release(a);
}
