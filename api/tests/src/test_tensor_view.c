/*
** EPITECH PROJECT, 2026
** tensor_backend
** File description:
** tensor_view unit tests
*/
#include "main.h"
#include <criterion/criterion.h>

static tensor_t *new_i32(uint64_t rows, uint64_t cols)
{
    const uint64_t shape[2] = {rows, cols};
    tensor_t *t = tensor_new(2, shape, 2, DT_INT32);
    int32_t *data = NULL;

    cr_assert_not_null(t, "%s", last_error());
    data = storage_data(t->storage);
    for (uint64_t i = 0; i < rows * cols; i++)
        data[i] = (int32_t)i;
    return t;
}

Test(tensor_view, shares_the_storage)
{
    tensor_t *t = new_i32(2, 3);
    const uint64_t shape[2] = {2, 3};
    const uint64_t strides[2] = {3, 1};
    tensor_t *v = tensor_view(t, 2, shape, 2, strides, 0);

    cr_assert_not_null(v, "%s", last_error());
    cr_assert_eq(v->storage, t->storage);
    cr_assert_eq(storage_refcount(t->storage), 2);
    cr_assert(tensor_is_valid("test", v));
    tensor_release(v);
    cr_assert_eq(storage_refcount(t->storage), 1);
    tensor_release(t);
}

Test(tensor_view, reads_through_offset_and_strides)
{
    tensor_t *t = new_i32(3, 4);
    const uint64_t shape[2] = {2, 2};
    const uint64_t strides[2] = {4, 2};
    tensor_t *v = tensor_view(t, 2, shape, 2, strides, 1);
    const int64_t idx[2] = {1, 1};
    int32_t out = -1;

    cr_assert_not_null(v, "%s", last_error());
    cr_assert(tensor_get(v, idx, 2, &out), "%s", last_error());
    cr_assert_eq(out, 1 + 4 + 2);
    tensor_release(v);
    tensor_release(t);
}

Test(tensor_view, scalar_view)
{
    tensor_t *t = new_i32(2, 2);
    tensor_t *v = tensor_view(t, 0, NULL, 0, NULL, 3);
    int32_t out = -1;

    cr_assert_not_null(v, "%s", last_error());
    cr_assert(tensor_get(v, NULL, 0, &out));
    cr_assert_eq(out, 3);
    tensor_release(v);
    tensor_release(t);
}

Test(tensor_view, exact_fit_and_one_too_far)
{
    tensor_t *t = new_i32(2, 2);
    const uint64_t shape[1] = {2};
    const uint64_t strides[1] = {1};
    tensor_t *ok = tensor_view(t, 1, shape, 1, strides, 2);
    tensor_t *bad = tensor_view(t, 1, shape, 1, strides, 3);

    cr_assert_not_null(ok, "%s", last_error());
    cr_assert_null(bad);
    cr_assert_str_eq(last_error(),
        "tensor_view: view needs 20 bytes, storage holds 16");
    tensor_release(ok);
    tensor_release(t);
}

Test(tensor_view, empty_view)
{
    tensor_t *t = new_i32(2, 2);
    const uint64_t shape[2] = {0, 5};
    const uint64_t strides[2] = {5, 1};
    tensor_t *v = tensor_view(t, 2, shape, 2, strides, 0);

    cr_assert_not_null(v, "%s", last_error());
    cr_assert_eq(tensor_numel(v), 0);
    tensor_release(v);
    tensor_release(t);
}

Test(tensor_view, rejects_invalid_arguments)
{
    tensor_t *t = new_i32(2, 2);
    const uint64_t shape[2] = {2, 2};
    const uint64_t strides[2] = {2, 1};

    cr_assert_null(tensor_view(NULL, 2, shape, 2, strides, 0));
    cr_assert_null(tensor_view(t, 9, shape, 9, strides, 0));
    cr_assert_str_eq(last_error(),
        "tensor_view: invalid ndim or shape (ndim 9, shape_len 9, max 8)");
    cr_assert_null(tensor_view(t, 2, shape, 1, strides, 0));
    cr_assert_null(tensor_view(t, 2, NULL, 2, strides, 0));
    cr_assert_null(tensor_view(t, 2, shape, 2, NULL, 0));
    cr_assert_str_eq(last_error(),
        "tensor_view: strides is NULL for 2 dimensions");
    tensor_release(t);
}

Test(tensor_view, rejects_overflows)
{
    tensor_t *t = new_i32(2, 2);
    const uint64_t shape[1] = {UINT64_MAX};
    const uint64_t strides[1] = {UINT64_MAX};

    cr_assert_null(tensor_view(t, 1, shape, 1, strides, 0));
    cr_assert_null(tensor_view(t, 1, shape, 1, strides, SIZE_MAX));
    tensor_release(t);
}

/* A view of a view must start where the first view starts (issue 14). */
Test(tensor_view, view_of_a_view_keeps_the_offset)
{
    tensor_t *t = new_i32(1, 6);
    tensor_t *a = tensor_narrow(t, 1, 2, 4);
    tensor_t *b = NULL;
    tensor_t *r = NULL;
    const int32_t *data = NULL;

    cr_assert_not_null(a, "%s", last_error());
    cr_assert_eq(a->offset, 2);
    b = tensor_narrow(a, 1, 1, 2);
    cr_assert_not_null(b, "%s", last_error());
    cr_assert_eq(b->offset, 3, "second narrow: offset %zu", b->offset);
    r = tensor_reshape(a, 1, (int64_t[]){4});
    cr_assert_not_null(r, "%s", last_error());
    data = tensor_const_data(r);
    for (int32_t i = 0; i < 4; i++)
        cr_assert_eq(data[i], 2 + i, "reshape of a view, element %d", i);
    data = tensor_const_data(b);
    cr_assert_eq(data[0], 3);
    cr_assert_eq(data[1], 4);
    tensor_release(r);
    tensor_release(b);
    tensor_release(a);
    tensor_release(t);
}
