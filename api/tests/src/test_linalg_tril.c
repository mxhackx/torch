/*
** EPITECH PROJECT, 2026
** tensor_backend
** File description:
** linalg_tril and linalg_triu unit tests
*/
#include "main.h"
#include "../../src/linalg/include/proto.h"
#include <criterion/criterion.h>
#include <string.h>

static tensor_t *seq(uint8_t ndim, const uint64_t *shape, size_t count)
{
    double vals[64];
    tensor_t *t = NULL;

    for (size_t i = 0; i < count; i++)
        vals[i] = (double)i;
    t = tensor_from_data(vals, count * sizeof(double), ndim, shape, DT_FLOAT64);
    cr_assert_not_null(t, "%s", last_error());
    return t;
}

static void check(const tensor_t *d, uint8_t ndim, const uint64_t *shape,
    const double *expected, size_t count)
{
    const double *data = NULL;

    cr_assert_not_null(d, "%s", last_error());
    cr_assert_eq(tensor_ndim(d), ndim);
    for (uint8_t i = 0; i < ndim; i++)
        cr_assert_eq(tensor_shape(d)[i], shape[i], "dim %u", i);
    data = tensor_const_data(d);
    for (size_t i = 0; i < count; i++)
        cr_assert_float_eq(data[i], expected[i], 0.0, "element %zu", i);
}

static void run(tensor_t *(*fn)(const tensor_t *, int64_t), uint8_t ndim,
    const uint64_t *shape, size_t count, int64_t k, const double *expected)
{
    tensor_t *m = seq(ndim, shape, count);
    tensor_t *r = fn(m, k);

    check(r, ndim, shape, expected, count);
    tensor_release(r);
    tensor_release(m);
}

Test(linalg_tril, main_diagonal)
{
    const uint64_t s[2] = {3, 3};
    const double e[9] = {0, 0, 0, 3, 4, 0, 6, 7, 8};

    run(linalg_tril, 2, s, 9, 0, e);
}

Test(linalg_tril, positive_k)
{
    const uint64_t s[2] = {3, 3};
    const double e[9] = {0, 1, 0, 3, 4, 5, 6, 7, 8};

    run(linalg_tril, 2, s, 9, 1, e);
}

Test(linalg_tril, negative_k)
{
    const uint64_t s[2] = {3, 3};
    const double e[9] = {0, 0, 0, 3, 0, 0, 6, 7, 0};

    run(linalg_tril, 2, s, 9, -1, e);
}

Test(linalg_tril, wide_and_tall)
{
    const uint64_t wide[2] = {2, 3};
    const uint64_t tall[2] = {3, 2};
    const double ew[6] = {0, 0, 0, 3, 4, 0};
    const double et[6] = {0, 0, 2, 3, 4, 5};

    run(linalg_tril, 2, wide, 6, 0, ew);
    run(linalg_tril, 2, tall, 6, 0, et);
}

Test(linalg_tril, batch)
{
    const uint64_t s[3] = {2, 2, 2};
    const double e[8] = {0, 0, 2, 3, 4, 0, 6, 7};

    run(linalg_tril, 3, s, 8, 0, e);
}

Test(linalg_tril, extreme_k)
{
    const uint64_t s[2] = {3, 3};
    const double all[9] = {0, 1, 2, 3, 4, 5, 6, 7, 8};
    const double none[9] = {0};

    run(linalg_tril, 2, s, 9, INT64_MAX, all);
    run(linalg_tril, 2, s, 9, INT64_MIN, none);
}

Test(linalg_tril, not_contiguous)
{
    const uint64_t s[2] = {3, 3};
    const double e[9] = {0, 0, 0, 1, 4, 0, 2, 5, 8};
    tensor_t *m = seq(2, s, 9);
    tensor_t *t = tensor_transpose(m, 0, 1);
    tensor_t *r = linalg_tril(t, 0);

    check(r, 2, s, e, 9);
    tensor_release(r);
    tensor_release(t);
    tensor_release(m);
}

Test(linalg_tril, integer_dtype_and_input_unchanged)
{
    const uint64_t s[2] = {2, 2};
    const int32_t vals[4] = {1, 2, 3, 4};
    tensor_t *m = tensor_from_data(vals, sizeof(vals), 2, s, DT_INT32);
    tensor_t *r = linalg_tril(m, 0);
    const int32_t *d = tensor_const_data(r);
    const int32_t *o = tensor_const_data(m);

    cr_assert_not_null(r, "%s", last_error());
    cr_assert_eq(tensor_dtype(r), DT_INT32);
    cr_assert_eq(d[0], 1);
    cr_assert_eq(d[1], 0);
    cr_assert_eq(d[2], 3);
    cr_assert_eq(d[3], 4);
    cr_assert_eq(o[1], 2);
    tensor_release(r);
    tensor_release(m);
}

Test(linalg_tril, errors)
{
    const uint64_t s[1] = {3};
    tensor_t *v = seq(1, s, 3);

    cr_assert_null(linalg_tril(NULL, 0));
    cr_assert_not_null(strstr(last_error(), "linalg_tril"));
    cr_assert_null(linalg_tril(v, 0));
    cr_assert_not_null(strstr(last_error(), "linalg_tril: ndim"));
    tensor_release(v);
}

Test(linalg_triu, main_diagonal)
{
    const uint64_t s[2] = {3, 3};
    const double e[9] = {0, 1, 2, 0, 4, 5, 0, 0, 8};

    run(linalg_triu, 2, s, 9, 0, e);
}

Test(linalg_triu, positive_k)
{
    const uint64_t s[2] = {3, 3};
    const double e[9] = {0, 1, 2, 0, 0, 5, 0, 0, 0};

    run(linalg_triu, 2, s, 9, 1, e);
}

Test(linalg_triu, negative_k)
{
    const uint64_t s[2] = {3, 3};
    const double e[9] = {0, 1, 2, 3, 4, 5, 0, 7, 8};

    run(linalg_triu, 2, s, 9, -1, e);
}

Test(linalg_triu, wide_and_tall)
{
    const uint64_t wide[2] = {2, 3};
    const uint64_t tall[2] = {3, 2};
    const double ew[6] = {0, 1, 2, 0, 4, 5};
    const double et[6] = {0, 1, 0, 3, 0, 0};

    run(linalg_triu, 2, wide, 6, 0, ew);
    run(linalg_triu, 2, tall, 6, 0, et);
}

Test(linalg_triu, batch)
{
    const uint64_t s[3] = {2, 2, 2};
    const double e[8] = {0, 1, 0, 3, 4, 5, 0, 7};

    run(linalg_triu, 3, s, 8, 0, e);
}

Test(linalg_triu, extreme_k)
{
    const uint64_t s[2] = {3, 3};
    const double all[9] = {0, 1, 2, 3, 4, 5, 6, 7, 8};
    const double none[9] = {0};

    run(linalg_triu, 2, s, 9, INT64_MIN, all);
    run(linalg_triu, 2, s, 9, INT64_MAX, none);
}

Test(linalg_triu, tril_plus_triu_covers_matrix)
{
    const uint64_t s[2] = {3, 3};
    tensor_t *m = seq(2, s, 9);
    tensor_t *lo = linalg_tril(m, -1);
    tensor_t *up = linalg_triu(m, 0);
    const double *a = tensor_const_data(lo);
    const double *b = tensor_const_data(up);
    const double *o = tensor_const_data(m);

    for (int i = 0; i < 9; i++)
        cr_assert_float_eq(a[i] + b[i], o[i], 0.0, "element %d", i);
    tensor_release(lo);
    tensor_release(up);
    tensor_release(m);
}

Test(linalg_triu, errors)
{
    const uint64_t s[1] = {3};
    tensor_t *v = seq(1, s, 3);

    cr_assert_null(linalg_triu(NULL, 0));
    cr_assert_not_null(strstr(last_error(), "linalg_triu"));
    cr_assert_null(linalg_triu(v, 0));
    cr_assert_not_null(strstr(last_error(), "linalg_triu: ndim"));
    tensor_release(v);
}

Test(linalg_tril, rectangular_offsets_match_numpy)
{
    const uint64_t s[2] = {3, 4};
    const double tril_p2[12] = {0, 1, 2, 0, 4, 5, 6, 7, 8, 9, 10, 11};
    const double tril_m2[12] = {0, 0, 0, 0, 0, 0, 0, 0, 8, 0, 0, 0};
    const double triu_p2[12] = {0, 0, 2, 3, 0, 0, 0, 7, 0, 0, 0, 0};
    const double triu_m2[12] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};

    run(linalg_tril, 2, s, 12, 2, tril_p2);
    run(linalg_tril, 2, s, 12, -2, tril_m2);
    run(linalg_triu, 2, s, 12, 2, triu_p2);
    run(linalg_triu, 2, s, 12, -2, triu_m2);
}
