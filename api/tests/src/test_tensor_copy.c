/*
** EPITECH PROJECT, 2026
** tensor_backend
** File description:
** tensor_copy unit tests
*/
#include "main.h"
#include <criterion/criterion.h>

static tensor_t *iota(uint64_t rows, uint64_t cols, dtype_t dtype)
{
    const uint64_t shape[2] = {rows, cols};
    tensor_t *t = tensor_new(2, shape, 2, dtype);
    int32_t *data = storage_data(t->storage);

    cr_assert_not_null(t, "%s", last_error());
    for (uint64_t i = 0; i < rows * cols && dtype == DT_INT32; i++)
        data[i] = (int32_t)i;
    return t;
}

static int32_t at(const tensor_t *t, int64_t y, int64_t x)
{
    const int64_t idx[2] = {y, x};
    int32_t out = -1;

    cr_assert(tensor_get(t, idx, 2, &out), "%s", last_error());
    return out;
}

Test(tensor_copy, contiguous_to_contiguous)
{
    tensor_t *src = iota(2, 3, DT_INT32);
    tensor_t *dst = tensor_zeros(2, src->shape, 2, DT_INT32);

    cr_assert(tensor_copy(dst, src), "%s", last_error());
    for (int i = 0; i < 6; i++)
        cr_assert_eq(at(dst, i / 3, i % 3), i);
    cr_assert_neq(dst->storage, src->storage);
    tensor_release(dst);
    tensor_release(src);
}

Test(tensor_copy, non_contiguous_source_into_contiguous)
{
    tensor_t *base = iota(2, 3, DT_INT32);
    const uint64_t shape[2] = {3, 2};
    const uint64_t strides[2] = {1, 3};
    tensor_t *src = tensor_view(base, 2, shape, 2, strides, 0);
    tensor_t *dst = tensor_zeros(2, shape, 2, DT_INT32);

    cr_assert(tensor_copy(dst, src), "%s", last_error());
    cr_assert(tensor_is_contiguous(dst));
    cr_assert_eq(at(dst, 0, 1), 3);
    cr_assert_eq(at(dst, 2, 0), 2);
    cr_assert_eq(at(dst, 2, 1), 5);
    tensor_release(dst);
    tensor_release(src);
    tensor_release(base);
}

Test(tensor_copy, contiguous_source_into_a_view_only_touches_the_view)
{
    tensor_t *big = tensor_zeros(2, (uint64_t[2]){3, 4}, 2, DT_INT32);
    const uint64_t vshape[2] = {2, 2};
    const uint64_t vstrides[2] = {4, 1};
    tensor_t *view = tensor_view(big, 2, vshape, 2, vstrides, 5);
    tensor_t *src = iota(2, 2, DT_INT32);
    const int32_t *data = storage_data(big->storage);
    int touched = 0;

    cr_assert(tensor_copy(view, src), "%s", last_error());
    for (int i = 0; i < 12; i++)
        touched += data[i] != 0;
    cr_assert_eq(touched, 3);
    cr_assert_eq(data[6], 1);
    cr_assert_eq(data[9], 2);
    cr_assert_eq(data[10], 3);
    tensor_release(src);
    tensor_release(view);
    tensor_release(big);
}

Test(tensor_copy, disjoint_views_of_the_same_storage)
{
    tensor_t *base = iota(4, 2, DT_INT32);
    const uint64_t shape[2] = {2, 2};
    const uint64_t strides[2] = {2, 1};
    tensor_t *top = tensor_view(base, 2, shape, 2, strides, 0);
    tensor_t *bottom = tensor_view(base, 2, shape, 2, strides, 4);

    cr_assert(tensor_copy(bottom, top), "%s", last_error());
    cr_assert_eq(at(base, 2, 0), 0);
    cr_assert_eq(at(base, 3, 1), 3);
    tensor_release(bottom);
    tensor_release(top);
    tensor_release(base);
}

Test(tensor_copy, interleaved_views_are_refused_as_overlapping)
{
    tensor_t *base = iota(2, 4, DT_INT32);
    const uint64_t shape[2] = {2, 2};
    const uint64_t strides[2] = {4, 1};
    tensor_t *left = tensor_view(base, 2, shape, 2, strides, 0);
    tensor_t *right = tensor_view(base, 2, shape, 2, strides, 2);

    cr_assert_not(tensor_copy(right, left));
    cr_assert_str_eq(last_error(),
        "tensor_copy: source and destination overlap in the same storage");
    tensor_release(right);
    tensor_release(left);
    tensor_release(base);
}

Test(tensor_copy, overlapping_views_are_refused)
{
    tensor_t *base = iota(2, 4, DT_INT32);
    const uint64_t shape[2] = {2, 2};
    const uint64_t strides[2] = {4, 1};
    tensor_t *a = tensor_view(base, 2, shape, 2, strides, 0);
    tensor_t *b = tensor_view(base, 2, shape, 2, strides, 1);

    cr_assert_not(tensor_copy(b, a));
    cr_assert_str_eq(last_error(),
        "tensor_copy: source and destination overlap in the same storage");
    cr_assert_eq(at(base, 0, 1), 1);
    tensor_release(b);
    tensor_release(a);
    tensor_release(base);
}

Test(tensor_copy, same_tensor_is_a_no_op)
{
    tensor_t *t = iota(2, 2, DT_INT32);

    cr_assert(tensor_copy(t, t));
    cr_assert_eq(at(t, 1, 1), 3);
    tensor_release(t);
}

Test(tensor_copy, scalar_and_empty)
{
    const double a = 4.5;
    const uint64_t empty[1] = {0};
    tensor_t *s = tensor_full(0, NULL, 0, DT_FLOAT64, &a);
    tensor_t *d = tensor_zeros(0, NULL, 0, DT_FLOAT64);
    tensor_t *e1 = tensor_new(1, empty, 1, DT_INT32);
    tensor_t *e2 = tensor_new(1, empty, 1, DT_INT32);
    double out = 0;

    cr_assert(tensor_copy(d, s), "%s", last_error());
    cr_assert(tensor_get(d, NULL, 0, &out));
    cr_assert_eq(out, 4.5);
    cr_assert(tensor_copy(e2, e1));
    tensor_release(e2);
    tensor_release(e1);
    tensor_release(d);
    tensor_release(s);
}

Test(tensor_copy, errors)
{
    tensor_t *a = iota(2, 3, DT_INT32);
    tensor_t *f = tensor_zeros(2, a->shape, 2, DT_FLOAT32);
    tensor_t *t = tensor_zeros(2, (uint64_t[2]){3, 2}, 2, DT_INT32);
    tensor_t *l = tensor_zeros(1, (uint64_t[1]){6}, 1, DT_INT32);

    cr_assert_not(tensor_copy(NULL, a));
    cr_assert_not(tensor_copy(a, NULL));
    cr_assert_str_eq(last_error(), "tensor_copy: dst or src is not valid");
    cr_assert_not(tensor_copy(f, a));
    cr_assert_str_eq(last_error(),
        "tensor_copy: dtype mismatch (int32 into float32)");
    cr_assert_not(tensor_copy(t, a));
    cr_assert_not(tensor_copy(l, a));
    tensor_release(l);
    tensor_release(t);
    tensor_release(f);
    tensor_release(a);
}
