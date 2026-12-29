/*
** EPITECH PROJECT, 2026
** tensor_backend
** File description:
** tensor_data, tensor_ndim, tensor_strides, tensor_nbytes, tensor_itemsize,
** tensor_dtype and tensor_is_contiguous unit tests
*/
#include "main.h"
#include <criterion/criterion.h>

static tensor_t *make(uint8_t ndim, const uint64_t *shape, dtype_t dtype)
{
    tensor_t *t = tensor_new(ndim, shape, dtype);

    cr_assert_not_null(t, "%s", last_error());
    return t;
}

/* An invalid tensor must be reported by name in the error message. */
static void check_invalid_message(const char *name)
{
    char expected[96];

    snprintf(expected, sizeof(expected), "%s: tensor is ", name);
    cr_assert_not_null(strstr(last_error(), expected), "%s", last_error());
    cr_assert(strstr(last_error(), "NULL") || strstr(last_error(), "not valid"),
        "%s", last_error());
}

Test(tensor_data, points_to_the_storage)
{
    const uint64_t shape[1] = {4};
    tensor_t *t = make(1, shape, DT_INT32);

    cr_assert_not_null(tensor_data(t));
    cr_assert_eq(tensor_data(t), storage_data(t->storage));
    tensor_release(t);
}

Test(tensor_data, written_data_is_read_back)
{
    const uint64_t shape[1] = {3};
    tensor_t *t = make(1, shape, DT_INT32);
    int32_t *data = tensor_data(t);
    int32_t out = 0;

    data[1] = 21;
    cr_assert(tensor_get(t, (int64_t[]){1}, 1, &out));
    cr_assert_eq(out, 21);
    tensor_release(t);
}

Test(tensor_data, empty_tensor_has_no_data)
{
    const uint64_t shape[2] = {2, 0};
    tensor_t *t = make(2, shape, DT_INT32);

    cr_assert_null(tensor_data(t));
    tensor_release(t);
}

Test(tensor_ndim, values)
{
    const uint64_t shape[MAX_NDIM] = {2, 2, 2, 2, 2, 2, 2, 2};

    for (uint8_t ndim = 0; ndim <= MAX_NDIM; ndim++) {
        tensor_t *t = make(ndim, shape, DT_INT32);

        cr_assert_eq(tensor_ndim(t), ndim);
        tensor_release(t);
    }
}

Test(tensor_strides, values)
{
    const uint64_t shape[3] = {2, 3, 4};
    tensor_t *t = make(3, shape, DT_FLOAT32);
    const uint64_t *strides = tensor_strides(t);

    cr_assert_not_null(strides);
    cr_assert_eq(strides[0], 12);
    cr_assert_eq(strides[1], 4);
    cr_assert_eq(strides[2], 1);
    tensor_release(t);
}

Test(tensor_nbytes, values)
{
    const uint64_t shape[3] = {2, 3, 4};
    const uint64_t empty[2] = {5, 0};
    tensor_t *t = make(3, shape, DT_INT32);
    tensor_t *e = make(2, empty, DT_INT32);

    cr_assert_eq(tensor_nbytes(t), 96);
    cr_assert_eq(tensor_nbytes(e), 0);
    tensor_release(t);
    tensor_release(e);
}

Test(tensor_itemsize, every_dtype)
{
    const uint64_t shape[1] = {2};

    for (int d = 0; d < DT_COUNT; d++) {
        tensor_t *t = make(1, shape, (dtype_t)d);

        cr_assert_eq(tensor_itemsize(t), dtype_size(d), "%s", dtype_name(d));
        tensor_release(t);
    }
}

Test(tensor_dtype, every_dtype)
{
    const uint64_t shape[1] = {2};

    for (int d = 0; d < DT_COUNT; d++) {
        tensor_t *t = make(1, shape, (dtype_t)d);

        cr_assert_eq(tensor_dtype(t), (dtype_t)d);
        tensor_release(t);
    }
}

Test(tensor_is_contiguous, new_tensors)
{
    const uint64_t shape[3] = {2, 3, 4};
    const uint64_t empty[2] = {4, 0};

    for (uint8_t ndim = 0; ndim <= 3; ndim++) {
        tensor_t *t = make(ndim, shape, DT_INT32);

        cr_assert(tensor_is_contiguous(t), "ndim %u", ndim);
        tensor_release(t);
    }
    tensor_t *e = make(2, empty, DT_INT32);

    cr_assert(tensor_is_contiguous(e));
    tensor_release(e);
}

Test(tensor_is_contiguous, transposed)
{
    const uint64_t shape[2] = {2, 3};
    const uint64_t view_shape[2] = {3, 2};
    const uint64_t view_strides[2] = {1, 3};
    tensor_t *t = make(2, shape, DT_INT32);
    tensor_t *view = tensor_view(t, 2, view_shape, view_strides, 0);

    cr_assert_not_null(view, "%s", last_error());
    cr_assert(tensor_is_contiguous(t));
    cr_assert_not(tensor_is_contiguous(view));
    tensor_release(view);
    tensor_release(t);
}

Test(tensor_is_contiguous, strided_and_expanded)
{
    const uint64_t shape[1] = {10};
    const uint64_t view_shape[1] = {5};
    const uint64_t stride_two[1] = {2};
    const uint64_t stride_zero[1] = {0};
    const uint64_t stride_one[1] = {1};
    tensor_t *t = make(1, shape, DT_INT32);
    tensor_t *strided = tensor_view(t, 1, view_shape, stride_two, 0);
    tensor_t *expanded = tensor_view(t, 1, view_shape, stride_zero, 0);
    tensor_t *prefix = tensor_view(t, 1, view_shape, stride_one, 0);

    cr_assert_not_null(strided);
    cr_assert_not_null(expanded);
    cr_assert_not_null(prefix);
    cr_assert_not(tensor_is_contiguous(strided));
    cr_assert_not(tensor_is_contiguous(expanded));
    cr_assert(tensor_is_contiguous(prefix));
    tensor_release(strided);
    tensor_release(expanded);
    tensor_release(prefix);
    tensor_release(t);
}

Test(tensor_is_contiguous, offset_view_of_a_row)
{
    const uint64_t shape[2] = {3, 4};
    tensor_t *t = make(2, shape, DT_INT32);

    t->ndim = 1;
    t->shape[0] = 4;
    t->strides[0] = 1;
    t->offset = 4;
    cr_assert(tensor_is_contiguous(t));
    t->ndim = 2;
    tensor_release(t);
}

Test(tensor_data_accessors, invalid_tensor_is_reported)
{
    clear_error();
    tensor_data(NULL);
    check_invalid_message("tensor_data");
    tensor_ndim(NULL);
    check_invalid_message("tensor_ndim");
    tensor_strides(NULL);
    check_invalid_message("tensor_strides");
    tensor_nbytes(NULL);
    check_invalid_message("tensor_nbytes");
    tensor_itemsize(NULL);
    check_invalid_message("tensor_itemsize");
    tensor_dtype(NULL);
    check_invalid_message("tensor_dtype");
    tensor_is_contiguous(NULL);
    check_invalid_message("tensor_is_contiguous");
}

