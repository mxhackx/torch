/*
** EPITECH PROJECT, 2026
** tensor_backend
** File description:
** linalg_diagonal unit tests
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

Test(linalg_diagonal, square)
{
    const uint64_t shape[2] = {3, 3};
    const uint64_t out[1] = {3};
    const double exp[3] = {0, 4, 8};
    tensor_t *m = seq(2, shape, 9);
    tensor_t *d = linalg_diagonal(m, 0);

    check(d, 1, out, exp, 3);
    tensor_release(d);
    tensor_release(m);
}

Test(linalg_diagonal, wide_and_tall)
{
    const uint64_t wide[2] = {2, 4};
    const uint64_t tall[2] = {4, 2};
    const uint64_t out[1] = {2};
    const double exp_wide[2] = {0, 5};
    const double exp_tall[2] = {0, 3};
    tensor_t *w = seq(2, wide, 8);
    tensor_t *t = seq(2, tall, 8);
    tensor_t *dw = linalg_diagonal(w, 0);
    tensor_t *dt = linalg_diagonal(t, 0);

    check(dw, 1, out, exp_wide, 2);
    check(dt, 1, out, exp_tall, 2);
    tensor_release(dw);
    tensor_release(dt);
    tensor_release(w);
    tensor_release(t);
}

Test(linalg_diagonal, batch)
{
    const uint64_t shape[3] = {2, 2, 3};
    const uint64_t out[2] = {2, 2};
    const double exp[4] = {0, 4, 6, 10};
    tensor_t *m = seq(3, shape, 12);
    tensor_t *d = linalg_diagonal(m, 0);

    check(d, 2, out, exp, 4);
    tensor_release(d);
    tensor_release(m);
}

Test(linalg_diagonal, six_dimensions)
{
    const uint64_t shape[6] = {2, 1, 2, 1, 2, 3};
    const uint64_t out[5] = {2, 1, 2, 1, 2};
    const double exp[8] = {0, 4, 6, 10, 12, 16, 18, 22};
    tensor_t *m = seq(6, shape, 24);
    tensor_t *d = linalg_diagonal(m, 0);

    check(d, 5, out, exp, 8);
    tensor_release(d);
    tensor_release(m);
}

Test(linalg_diagonal, non_contiguous)
{
    const uint64_t shape[2] = {2, 3};
    const uint64_t out[1] = {2};
    const double exp[2] = {0, 4};
    tensor_t *m = seq(2, shape, 6);
    tensor_t *t = tensor_transpose(m, 0, 1);
    tensor_t *d = t ? linalg_diagonal(t, 0) : NULL;

    check(d, 1, out, exp, 2);
    tensor_release(d);
    tensor_release(t);
    tensor_release(m);
}

Test(linalg_diagonal, matches_diag_on_matrices)
{
    const uint64_t shape[2] = {3, 4};
    tensor_t *m = seq(2, shape, 12);
    tensor_t *a = linalg_diagonal(m, 0);
    tensor_t *b = linalg_diag(m, 0);

    cr_assert_not_null(a, "%s", last_error());
    cr_assert_not_null(b, "%s", last_error());
    cr_assert(tensor_equal_exact(a, b));
    tensor_release(a);
    tensor_release(b);
    tensor_release(m);
}

Test(linalg_diagonal, every_dtype)
{
    const uint64_t shape[3] = {2, 2, 2};

    for (int d = 0; d < DT_COUNT; d++){
        tensor_t *m = tensor_ones(3, shape, 3, (dtype_t)d);
        tensor_t *r = m ? linalg_diagonal(m, 0) : NULL;

        cr_assert_not_null(r, "dtype %d: %s", d, last_error());
        cr_assert_eq(tensor_dtype(r), (dtype_t)d);
        tensor_release(r);
        tensor_release(m);
    }
}

Test(linalg_diagonal, zero_dimension_gives_empty)
{
    const uint64_t shape[2] = {0, 3};
    tensor_t *m = tensor_zeros(2, shape, 2, DT_FLOAT32);
    tensor_t *d = m ? linalg_diagonal(m, 0) : NULL;

    cr_assert_not_null(d, "%s", last_error());
    cr_assert_eq(tensor_numel(d), 0);
    tensor_release(d);
    tensor_release(m);
}

Test(linalg_diagonal, ndim_below_two_is_rejected)
{
    const uint64_t shape[1] = {3};
    tensor_t *v = tensor_zeros(1, shape, 1, DT_FLOAT32);

    clear_error();
    cr_assert_null(linalg_diagonal(v, 0));
    cr_assert(strstr(last_error(), "linalg_diagonal"), "%s", last_error());
    tensor_release(v);
}

Test(linalg_diagonal, null_is_rejected)
{
    clear_error();
    cr_assert_null(linalg_diagonal(NULL, 0));
    cr_assert_neq(last_error()[0], '\0');
}
