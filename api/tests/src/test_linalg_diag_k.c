/*
** EPITECH PROJECT, 2026
** tensor_backend
** File description:
** linalg_diag and linalg_diagonal offset (k) unit tests
*/
#include "main.h"
#include "../../src/linalg/include/proto.h"
#include <criterion/criterion.h>

static tensor_t *seq(uint8_t ndim, const uint64_t *shape, size_t count)
{
    double vals[512];
    tensor_t *t = NULL;

    for (size_t i = 0; i < count; i++)
        vals[i] = (double)i;
    t = tensor_from_data(vals, count * sizeof(double), ndim, shape, ndim,
        DT_FLOAT64);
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

Test(linalg_diagonal_k, above_wide)
{
    const uint64_t shape[2] = {3, 4};
    const uint64_t out[1] = {3};
    const double exp[3] = {1, 6, 11};
    tensor_t *m = seq(2, shape, 12);
    tensor_t *d = linalg_diagonal(m, 1);

    check(d, 1, out, exp, 3);
    tensor_release(d);
    tensor_release(m);
}

Test(linalg_diagonal_k, above_square_is_shorter)
{
    const uint64_t shape[2] = {3, 3};
    const uint64_t out[1] = {2};
    const double exp[2] = {1, 5};
    tensor_t *m = seq(2, shape, 9);
    tensor_t *d = linalg_diagonal(m, 1);

    check(d, 1, out, exp, 2);
    tensor_release(d);
    tensor_release(m);
}

Test(linalg_diagonal_k, below)
{
    const uint64_t shape[2] = {3, 4};
    const uint64_t out[1] = {2};
    const double exp[2] = {4, 9};
    tensor_t *m = seq(2, shape, 12);
    tensor_t *d = linalg_diagonal(m, -1);

    check(d, 1, out, exp, 2);
    tensor_release(d);
    tensor_release(m);
}

Test(linalg_diagonal_k, last_element_and_out_of_range)
{
    const uint64_t shape[2] = {3, 4};
    const uint64_t one[1] = {1};
    const uint64_t none[1] = {0};
    const double exp[1] = {3};
    tensor_t *m = seq(2, shape, 12);
    tensor_t *last = linalg_diagonal(m, 3);
    tensor_t *far = linalg_diagonal(m, 4);
    tensor_t *below = linalg_diagonal(m, -3);
    tensor_t *huge = linalg_diagonal(m, INT64_MIN);

    check(last, 1, one, exp, 1);
    check(far, 1, none, NULL, 0);
    check(below, 1, none, NULL, 0);
    check(huge, 1, none, NULL, 0);
    tensor_release(last);
    tensor_release(far);
    tensor_release(below);
    tensor_release(huge);
    tensor_release(m);
}

Test(linalg_diagonal_k, batch)
{
    const uint64_t shape[3] = {2, 2, 3};
    const uint64_t out[2] = {2, 2};
    const double exp[4] = {1, 5, 7, 11};
    tensor_t *m = seq(3, shape, 12);
    tensor_t *d = linalg_diagonal(m, 1);

    check(d, 2, out, exp, 4);
    tensor_release(d);
    tensor_release(m);
}

Test(linalg_diag_k, vector_above)
{
    const uint64_t shape[1] = {2};
    const uint64_t out[2] = {3, 3};
    const double exp[9] = {0, 0, 0, 0, 0, 1, 0, 0, 0};
    tensor_t *v = seq(1, shape, 2);
    tensor_t *d = linalg_diag(v, 1);
    const double *p = NULL;

    check(d, 2, out, exp, 0);
    p = tensor_const_data(d);
    cr_assert_float_eq(p[0 * 3 + 1], 0, 0.0);
    cr_assert_float_eq(p[1 * 3 + 2], 1, 0.0);
    cr_assert_float_eq(p[0 * 3 + 0], 0, 0.0);
    cr_assert_float_eq(p[1 * 3 + 0], 0, 0.0);
    tensor_release(d);
    tensor_release(v);
}

Test(linalg_diag_k, vector_below)
{
    const uint64_t shape[1] = {3};
    const uint64_t out[2] = {4, 4};
    tensor_t *v = seq(1, shape, 3);
    tensor_t *d = linalg_diag(v, -1);
    const double *p = NULL;

    check(d, 2, out, NULL, 0);
    p = tensor_const_data(d);
    cr_assert_float_eq(p[1 * 4 + 0], 0, 0.0);
    cr_assert_float_eq(p[2 * 4 + 1], 1, 0.0);
    cr_assert_float_eq(p[3 * 4 + 2], 2, 0.0);
    cr_assert_float_eq(p[0], 0, 0.0);
    tensor_release(d);
    tensor_release(v);
}

Test(linalg_diag_k, round_trip)
{
    const uint64_t shape[1] = {4};
    tensor_t *v = seq(1, shape, 4);
    tensor_t *m = linalg_diag(v, -2);
    tensor_t *back = m ? linalg_diag(m, -2) : NULL;

    cr_assert_not_null(back, "%s", last_error());
    cr_assert(tensor_equal_exact(v, back));
    tensor_release(back);
    tensor_release(m);
    tensor_release(v);
}

Test(linalg_diag_k, matrix_agrees_with_diagonal)
{
    const uint64_t shape[2] = {4, 5};
    tensor_t *m = seq(2, shape, 20);

    for (int64_t k = -5; k <= 6; k++){
        tensor_t *a = linalg_diag(m, k);
        tensor_t *b = linalg_diagonal(m, k);

        cr_assert_not_null(a, "k=%ld: %s", (long)k, last_error());
        cr_assert_not_null(b, "k=%ld: %s", (long)k, last_error());
        cr_assert(tensor_equal_exact(a, b), "k=%ld", (long)k);
        tensor_release(a);
        tensor_release(b);
    }
    tensor_release(m);
}

Test(linalg_diag_k, vector_k_too_large)
{
    const uint64_t shape[1] = {3};
    tensor_t *v = seq(1, shape, 3);
    tensor_t *d = linalg_diag(v, INT64_MAX);

    cr_assert_null(d);
    cr_assert_neq(last_error()[0], '\0');
    tensor_release(v);
}
