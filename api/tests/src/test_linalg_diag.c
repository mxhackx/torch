/*
** EPITECH PROJECT, 2026
** tensor_backend
** File description:
** linalg_diag unit tests
*/
#include "main.h"
#include "../../src/linalg/include/proto.h"
#include <criterion/criterion.h>

static tensor_t *make(uint8_t ndim, const uint64_t *shape, const double *vals,
    size_t count)
{
    tensor_t *t = tensor_from_data(vals, count * sizeof(double), ndim, shape,
        ndim, DT_FLOAT64);

    cr_assert_not_null(t, "%s", last_error());
    return t;
}

Test(linalg_diag, vector_to_matrix)
{
    const uint64_t shape[1] = {3};
    const double vals[3] = {1, 2, 3};
    const double expected[9] = {1, 0, 0, 0, 2, 0, 0, 0, 3};
    tensor_t *v = make(1, shape, vals, 3);
    tensor_t *d = linalg_diag(v, 0);
    const double *data = NULL;

    cr_assert_not_null(d, "%s", last_error());
    cr_assert_eq(tensor_ndim(d), 2);
    cr_assert_eq(tensor_shape(d)[0], 3);
    cr_assert_eq(tensor_shape(d)[1], 3);
    data = tensor_const_data(d);
    for (int i = 0; i < 9; i++)
        cr_assert_float_eq(data[i], expected[i], 0.0, "element %d", i);
    tensor_release(d);
    tensor_release(v);
}

Test(linalg_diag, matrix_to_vector_square)
{
    const uint64_t shape[2] = {3, 3};
    const double vals[9] = {1, 2, 3, 4, 5, 6, 7, 8, 9};
    tensor_t *m = make(2, shape, vals, 9);
    tensor_t *d = linalg_diag(m, 0);
    const double *data = NULL;

    cr_assert_not_null(d, "%s", last_error());
    cr_assert_eq(tensor_ndim(d), 1);
    cr_assert_eq(tensor_shape(d)[0], 3);
    data = tensor_const_data(d);
    cr_assert_float_eq(data[0], 1, 0.0);
    cr_assert_float_eq(data[1], 5, 0.0);
    cr_assert_float_eq(data[2], 9, 0.0);
    tensor_release(d);
    tensor_release(m);
}

Test(linalg_diag, matrix_to_vector_wide)
{
    const uint64_t shape[2] = {2, 4};
    const double vals[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    tensor_t *m = make(2, shape, vals, 8);
    tensor_t *d = linalg_diag(m, 0);
    const double *data = NULL;

    cr_assert_not_null(d, "%s", last_error());
    cr_assert_eq(tensor_shape(d)[0], 2);
    data = tensor_const_data(d);
    cr_assert_float_eq(data[0], 1, 0.0);
    cr_assert_float_eq(data[1], 6, 0.0);
    tensor_release(d);
    tensor_release(m);
}

Test(linalg_diag, matrix_to_vector_tall)
{
    const uint64_t shape[2] = {4, 2};
    const double vals[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    tensor_t *m = make(2, shape, vals, 8);
    tensor_t *d = linalg_diag(m, 0);
    const double *data = NULL;

    cr_assert_not_null(d, "%s", last_error());
    cr_assert_eq(tensor_shape(d)[0], 2, "length must be min(rows, cols)");
    data = tensor_const_data(d);
    cr_assert_float_eq(data[0], 1, 0.0);
    cr_assert_float_eq(data[1], 4, 0.0);
    tensor_release(d);
    tensor_release(m);
}

Test(linalg_diag, single_element)
{
    const uint64_t shape[1] = {1};
    const double vals[1] = {7};
    tensor_t *v = make(1, shape, vals, 1);
    tensor_t *d = linalg_diag(v, 0);

    cr_assert_not_null(d, "%s", last_error());
    cr_assert_eq(tensor_shape(d)[0], 1);
    cr_assert_float_eq(((const double *)tensor_const_data(d))[0], 7, 0.0);
    tensor_release(d);
    tensor_release(v);
}

Test(linalg_diag, round_trip)
{
    const uint64_t shape[1] = {4};
    const double vals[4] = {1.5, -2, 0, 9};
    tensor_t *v = make(1, shape, vals, 4);
    tensor_t *m = linalg_diag(v, 0);
    tensor_t *back = m ? linalg_diag(m, 0) : NULL;

    cr_assert_not_null(back, "%s", last_error());
    cr_assert(tensor_equal_exact(v, back));
    tensor_release(back);
    tensor_release(m);
    tensor_release(v);
}

Test(linalg_diag, every_dtype_vector_to_matrix)
{
    const uint64_t shape[1] = {2};

    for (int d = 0; d < DT_COUNT; d++){
        tensor_t *v = tensor_ones(1, shape, 1, (dtype_t)d);
        tensor_t *m = v ? linalg_diag(v, 0) : NULL;

        cr_assert_not_null(m, "dtype %d: %s", d, last_error());
        cr_assert_eq(tensor_dtype(m), (dtype_t)d);
        tensor_release(m);
        tensor_release(v);
    }
}

Test(linalg_diag, non_contiguous_matrix)
{
    const uint64_t shape[2] = {2, 3};
    const double vals[6] = {1, 2, 3, 4, 5, 6};
    tensor_t *m = make(2, shape, vals, 6);
    tensor_t *t = tensor_transpose(m, 0, 1);
    tensor_t *d = t ? linalg_diag(t, 0) : NULL;
    const double *data = NULL;

    cr_assert_not_null(d, "%s", last_error());
    cr_assert_eq(tensor_shape(d)[0], 2);
    data = tensor_const_data(d);
    cr_assert_float_eq(data[0], 1, 0.0);
    cr_assert_float_eq(data[1], 5, 0.0);
    tensor_release(d);
    tensor_release(t);
    tensor_release(m);
}

Test(linalg_diag, ndim_three_is_rejected)
{
    const uint64_t shape[3] = {2, 2, 2};
    tensor_t *t = tensor_zeros(3, shape, 3, DT_FLOAT32);

    clear_error();
    cr_assert_null(linalg_diag(t, 0));
    cr_assert_neq(last_error()[0], '\0');
    tensor_release(t);
}

Test(linalg_diag, null_tensor_is_rejected)
{
    clear_error();
    cr_assert_null(linalg_diag(NULL, 0));
    cr_assert_neq(last_error()[0], '\0');
}
