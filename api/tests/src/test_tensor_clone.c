/*
** EPITECH PROJECT, 2026
** tensor_backend
** File description:
** tensor_clone unit tests
*/
#include "main.h"
#include <criterion/criterion.h>

static tensor_t *iota(uint64_t rows, uint64_t cols)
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

Test(tensor_clone, contiguous_tensor)
{
    tensor_t *t = iota(2, 3);
    tensor_t *c = tensor_clone(t);
    const int32_t *data = NULL;

    cr_assert_not_null(c, "%s", last_error());
    cr_assert_neq(c->storage, t->storage);
    cr_assert_eq(storage_refcount(c->storage), 1);
    cr_assert(tensor_is_contiguous(c));
    data = storage_data(c->storage);
    for (int i = 0; i < 6; i++)
        cr_assert_eq(data[i], i);
    tensor_release(c);
    tensor_release(t);
}

Test(tensor_clone, is_independent)
{
    tensor_t *t = iota(2, 3);
    tensor_t *c = tensor_clone(t);
    const int32_t value = 100;
    const int64_t idx[2] = {0, 0};
    int32_t out = -1;

    cr_assert(tensor_set(c, idx, 2, &value));
    cr_assert(tensor_get(t, idx, 2, &out));
    cr_assert_eq(out, 0);
    tensor_release(c);
    tensor_release(t);
}

static void check_same_layout(const tensor_t *c, const tensor_t *t)
{
    cr_assert_eq(c->ndim, t->ndim);
    cr_assert_eq(c->dtype, t->dtype);
    cr_assert_eq(c->offset, t->offset);
    for (int i = 0; i < t->ndim; i++){
        cr_assert_eq(c->shape[i], t->shape[i]);
        cr_assert_eq(c->strides[i], t->strides[i]);
    }
    cr_assert_neq(c->storage, t->storage);
    cr_assert_eq(storage_nbytes(c->storage), storage_nbytes(t->storage));
}

Test(tensor_clone, keeps_the_layout_of_a_non_contiguous_view)
{
    tensor_t *t = iota(2, 3);
    const uint64_t shape[2] = {3, 2};
    const uint64_t strides[2] = {1, 3};
    tensor_t *v = tensor_view(t, 2, shape, 2, strides, 0);
    tensor_t *c = tensor_clone(v);
    const int64_t idx[2] = {2, 1};
    int32_t out = -1;

    cr_assert_not_null(c, "%s", last_error());
    check_same_layout(c, v);
    cr_assert_not(tensor_is_contiguous(c));
    cr_assert(tensor_get(c, idx, 2, &out));
    cr_assert_eq(out, 5);
    tensor_release(c);
    tensor_release(v);
    tensor_release(t);
}

Test(tensor_clone, keeps_the_offset_of_a_view)
{
    tensor_t *t = iota(3, 4);
    const uint64_t shape[2] = {2, 2};
    const uint64_t strides[2] = {4, 1};
    tensor_t *v = tensor_view(t, 2, shape, 2, strides, 5);
    tensor_t *c = tensor_clone(v);
    const int64_t idx[2] = {1, 1};
    const int32_t value = 77;
    int32_t out = -1;

    cr_assert_not_null(c, "%s", last_error());
    check_same_layout(c, v);
    cr_assert(tensor_get(c, idx, 2, &out));
    cr_assert_eq(out, 10);
    cr_assert(tensor_set(c, idx, 2, &value));
    cr_assert(tensor_get(v, idx, 2, &out));
    cr_assert_eq(out, 10);
    tensor_release(c);
    tensor_release(v);
    tensor_release(t);
}

Test(tensor_clone, scalar_and_empty)
{
    const double value = 3.5;
    const uint64_t empty[1] = {0};
    tensor_t *s = tensor_full(0, NULL, 0, DT_FLOAT64, &value);
    tensor_t *e = tensor_new(1, empty, 1, DT_FLOAT64);
    tensor_t *cs = tensor_clone(s);
    tensor_t *ce = tensor_clone(e);
    double out = 0;

    cr_assert_not_null(cs, "%s", last_error());
    cr_assert(tensor_get(cs, NULL, 0, &out));
    cr_assert_eq(out, 3.5);
    cr_assert_not_null(ce, "%s", last_error());
    cr_assert_eq(tensor_numel(ce), 0);
    tensor_release(cs);
    tensor_release(ce);
    tensor_release(s);
    tensor_release(e);
}

Test(tensor_clone, invalid_tensor)
{
    cr_assert_null(tensor_clone(NULL));
    cr_assert_str_eq(last_error(), "tensor_clone: tensor is not valid");
}
