/*
** EPITECH PROJECT, 2026
** tensor_backend
** File description:
** linalg_eye unit tests
*/
#include "main.h"
#include "../../src/linalg/include/proto.h"
#include <criterion/criterion.h>

static double read_at(const tensor_t *t, int64_t row, int64_t col)
{
    int64_t idx[2] = {row, col};
    union { float f; double d; int32_t i32; int64_t i64; uint8_t u8; } v = {0};

    cr_assert(tensor_get(t, idx, 2, &v), "%s", last_error());
    switch (tensor_dtype(t)) {
    case DT_FLOAT32: return v.f;
    case DT_FLOAT64: return v.d;
    case DT_INT32: return v.i32;
    case DT_INT64: return (double)v.i64;
    default: return v.u8;
    }
}

static void check_identity(const tensor_t *t, uint64_t rows, uint64_t cols)
{
    for (uint64_t r = 0; r < rows; r++)
        for (uint64_t c = 0; c < cols; c++)
            cr_assert_float_eq(read_at(t, (int64_t)r, (int64_t)c),
                r == c ? 1.0 : 0.0, 0.0,
                "(%lu,%lu) dtype %d", r, c, tensor_dtype(t));
}

Test(linalg_eye, square_every_dtype)
{
    const uint64_t shape[2] = {3, 3};

    for (int d = 0; d < DT_COUNT; d++){
        tensor_t *t = linalg_eye(2, shape, (dtype_t)d);

        cr_assert_not_null(t, "%s", last_error());
        check_identity(t, 3, 3);
        tensor_release(t);
    }
}

Test(linalg_eye, rectangular_wide)
{
    const uint64_t shape[2] = {2, 4};
    tensor_t *t = linalg_eye(2, shape, DT_FLOAT64);

    cr_assert_not_null(t, "%s", last_error());
    check_identity(t, 2, 4);
    tensor_release(t);
}

Test(linalg_eye, rectangular_tall)
{
    const uint64_t shape[2] = {4, 2};
    tensor_t *t = linalg_eye(2, shape, DT_INT32);

    cr_assert_not_null(t, "%s", last_error());
    check_identity(t, 4, 2);
    tensor_release(t);
}

Test(linalg_eye, single_element)
{
    const uint64_t shape[2] = {1, 1};
    tensor_t *t = linalg_eye(2, shape, DT_FLOAT32);

    cr_assert_not_null(t, "%s", last_error());
    cr_assert_float_eq(read_at(t, 0, 0), 1.0, 0.0);
    tensor_release(t);
}

Test(linalg_eye, batch_identity_for_each_matrix)
{
    const uint64_t shape[3] = {3, 2, 2};
    tensor_t *t = linalg_eye(3, shape, DT_FLOAT32);
    float expected[12] = {1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 1};
    const float *data = NULL;

    cr_assert_not_null(t, "%s", last_error());
    data = tensor_const_data(t);
    for (int i = 0; i < 12; i++)
        cr_assert_float_eq(data[i], expected[i], 0.0, "element %d", i);
    tensor_release(t);
}

Test(linalg_eye, float_value_is_exactly_one)
{
    const uint64_t shape[2] = {2, 2};
    tensor_t *t = linalg_eye(2, shape, DT_FLOAT64);
    const double *data = NULL;

    cr_assert_not_null(t, "%s", last_error());
    data = tensor_const_data(t);
    cr_assert_eq(data[0], 1.0);
    cr_assert_eq(data[3], 1.0);
    cr_assert_eq(data[1], 0.0);
    tensor_release(t);
}

Test(linalg_eye, int64_no_garbage)
{
    const uint64_t shape[2] = {2, 2};
    tensor_t *t = linalg_eye(2, shape, DT_INT64);
    const int64_t *data = NULL;

    cr_assert_not_null(t, "%s", last_error());
    data = tensor_const_data(t);
    cr_assert_eq(data[0], 1);
    cr_assert_eq(data[1], 0);
    cr_assert_eq(data[2], 0);
    cr_assert_eq(data[3], 1);
    tensor_release(t);
}

Test(linalg_eye, zero_dimension_is_empty)
{
    const uint64_t shape[2] = {0, 3};
    tensor_t *t = linalg_eye(2, shape, DT_FLOAT32);

    if (t){
        cr_assert_eq(tensor_numel(t), 0);
        tensor_release(t);
    }
}

Test(linalg_eye, invalid_dtype_fails)
{
    const uint64_t shape[2] = {2, 2};

    clear_error();
    cr_assert_null(linalg_eye(2, shape, (dtype_t)99));
    cr_assert_neq(last_error()[0], '\0');
}

Test(linalg_eye, null_shape_fails)
{
    clear_error();
    cr_assert_null(linalg_eye(2, NULL, DT_FLOAT32));
    cr_assert_neq(last_error()[0], '\0');
}

Test(linalg_eye, ndim_below_two_is_rejected)
{
    const uint64_t shape[1] = {3};
    tensor_t *t = NULL;

    clear_error();
    t = linalg_eye(1, shape, DT_FLOAT32);
    cr_assert_null(t, "an identity needs at least 2 dimensions");
    if (t)
        tensor_release(t);
}
