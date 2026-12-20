/*
** EPITECH PROJECT, 2026
** tensor_backend
** File description:
** reshape, transpose, permute, squeeze, slice and narrow unit tests
*/
#include "main.h"
#include <criterion/criterion.h>
#include <string.h>

static const uint64_t shape23[2] = {2, 3};
static const int32_t values[6] = {0, 1, 2, 3, 4, 5};

static tensor_t *make(void)
{
    tensor_t *t = tensor_from_data(values, sizeof(values), 2, shape23, 2,
        DT_INT32);

    cr_assert_not_null(t, "%s", last_error());
    return t;
}

/* Compares shape and elements in logical order, then releases the tensor. */
static void expect(tensor_t *t, uint8_t ndim, const uint64_t *shape,
    const int32_t *data)
{
    tensor_t *wanted;

    cr_assert_not_null(t, "%s", last_error());
    cr_assert(tensor_is_valid("test", t), "%s", last_error());
    wanted = tensor_from_data(data, tensor_numel(t) * sizeof(*data), ndim,
        shape, ndim, DT_INT32);
    cr_assert(tensor_equal_exact(t, wanted));
    tensor_release(wanted);
    tensor_release(t);
}

Test(tensor_shape_ops, transpose_and_permute)
{
    const uint64_t shape[2] = {3, 2};
    const int32_t data[6] = {0, 3, 1, 4, 2, 5};
    const uint8_t dims[2] = {1, 0};
    tensor_t *t = make();
    tensor_t *v = tensor_transpose(t, 0, 1);

    cr_assert(tensor_same_storage(t, v));
    expect(v, 2, shape, data);
    expect(tensor_permute(t, dims), 2, shape, data);
    expect(tensor_transpose(t, 1, 1), 2, shape23, values);
    tensor_release(t);
}

Test(tensor_shape_ops, unsqueeze_and_squeeze)
{
    const uint64_t front[3] = {1, 2, 3};
    const uint64_t middle[3] = {2, 1, 3};
    const uint64_t back[3] = {2, 3, 1};
    tensor_t *t = make();
    tensor_t *u = tensor_unsqueeze(t, 1);

    expect(tensor_unsqueeze(t, 0), 3, front, values);
    expect(tensor_unsqueeze(t, 2), 3, back, values);
    expect(tensor_squeeze(u), 2, shape23, values);
    expect(u, 3, middle, values);
    tensor_release(t);
}

Test(tensor_shape_ops, squeeze_to_scalar)
{
    const uint64_t ones[2] = {1, 1};
    const int32_t seven = 7;
    tensor_t *t = tensor_from_data(&seven, sizeof(seven), 2, ones, 2,
        DT_INT32);

    cr_assert_not_null(t, "%s", last_error());
    expect(tensor_squeeze(t), 0, NULL, &seven);
    tensor_release(t);
}

Test(tensor_shape_ops, narrow_and_slice)
{
    const uint64_t row[2] = {1, 3};
    const uint64_t cols[2] = {2, 2};
    const int32_t last_row[3] = {3, 4, 5};
    const int32_t right[4] = {1, 2, 4, 5};
    const int32_t every_other[4] = {0, 2, 3, 5};
    tensor_t *t = make();

    expect(tensor_narrow(t, 0, -1, 1), 2, row, last_row);
    expect(tensor_narrow(t, 1, 1, 2), 2, cols, right);
    expect(tensor_slice(t, 1, 0, 100, 2), 2, cols, every_other);
    expect(tensor_slice(t, 1, -2, 3, 1), 2, cols, right);
    tensor_release(t);
}

Test(tensor_shape_ops, empty_slices)
{
    tensor_t *t = make();
    tensor_t *a = tensor_narrow(t, 1, 3, 0);
    tensor_t *b = tensor_slice(t, 0, 2, 1, 1);

    cr_assert_not_null(a, "%s", last_error());
    cr_assert_not_null(b, "%s", last_error());
    cr_assert(tensor_is_valid("test", a), "%s", last_error());
    cr_assert_eq(tensor_numel(a), 0);
    cr_assert_eq(tensor_numel(b), 0);
    tensor_release(b);
    tensor_release(a);
    tensor_release(t);
}

Test(tensor_shape_ops, reshape_shares_contiguous_data)
{
    const uint64_t shape[2] = {3, 2};
    const int64_t wanted[2] = {-1, 2};
    const int64_t flat[1] = {6};
    const uint64_t uflat[1] = {6};
    tensor_t *t = make();
    tensor_t *r = tensor_reshape(t, 2, wanted);

    cr_assert(tensor_same_storage(t, r));
    expect(r, 2, shape, values);
    expect(tensor_reshape(t, 1, flat), 1, uflat, values);
    tensor_release(t);
}

Test(tensor_shape_ops, reshape_copies_non_contiguous_data)
{
    const int64_t flat[1] = {6};
    const uint64_t uflat[1] = {6};
    const int32_t data[6] = {0, 3, 1, 4, 2, 5};
    tensor_t *t = make();
    tensor_t *v = tensor_transpose(t, 0, 1);
    tensor_t *r = tensor_reshape(v, 1, flat);

    cr_assert_not(tensor_same_storage(v, r));
    expect(r, 1, uflat, data);
    tensor_release(v);
    tensor_release(t);
}

Test(tensor_shape_ops, errors)
{
    const int64_t bad[1] = {5};
    const int64_t twice[2] = {-1, -1};
    const uint8_t repeated[2] = {0, 0};
    tensor_t *t = make();

    cr_assert_null(tensor_reshape(t, 1, bad));
    cr_assert_not_null(strstr(last_error(), "tensor_reshape:"));
    cr_assert_null(tensor_reshape(t, 2, twice));
    cr_assert_null(tensor_transpose(t, 0, 2));
    cr_assert_not_null(strstr(last_error(), "tensor_transpose:"));
    cr_assert_null(tensor_permute(t, repeated));
    cr_assert_null(tensor_permute(t, NULL));
    cr_assert_null(tensor_unsqueeze(t, 3));
    cr_assert_null(tensor_squeeze(NULL));
    cr_assert_null(tensor_narrow(t, 1, 2, 2));
    cr_assert_not_null(strstr(last_error(), "tensor_narrow:"));
    cr_assert_null(tensor_slice(t, 1, 0, 3, -1));
    cr_assert_not_null(strstr(last_error(), "tensor_slice:"));
    cr_assert_null(tensor_slice(t, 2, 0, 1, 1));
    tensor_release(t);
}
