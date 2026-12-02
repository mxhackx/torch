/*
** EPITECH PROJECT, 2026
** tensor_backend
** File description:
** tensor_fill, tensor_offset and tensor_const_data unit tests
*/
#include "main.h"
#include <criterion/criterion.h>

Test(tensor_fill, fills_a_whole_tensor)
{
    const uint64_t shape[3] = {2, 2, 3};
    const int32_t value = 5;
    tensor_t *t = tensor_zeros(3, shape, 3, DT_INT32);
    const int32_t *data = NULL;

    cr_assert_not_null(t, "%s", last_error());
    cr_assert(tensor_fill(t, &value), "%s", last_error());
    data = storage_data(t->storage);
    for (size_t i = 0; i < 12; i++)
        cr_assert_eq(data[i], 5);
    tensor_release(t);
}

Test(tensor_fill, only_touches_the_view)
{
    const uint64_t shape[2] = {3, 4};
    const uint64_t vshape[2] = {2, 2};
    const uint64_t vstrides[2] = {4, 1};
    const int32_t value = 9;
    tensor_t *t = tensor_zeros(2, shape, 2, DT_INT32);
    tensor_t *v = tensor_view(t, 2, vshape, 2, vstrides, 5);
    const int32_t *data = storage_data(t->storage);
    int count = 0;

    cr_assert_not_null(v, "%s", last_error());
    cr_assert(tensor_fill(v, &value), "%s", last_error());
    for (size_t i = 0; i < 12; i++)
        count += data[i] == 9;
    cr_assert_eq(count, 4);
    cr_assert_eq(data[5], 9);
    cr_assert_eq(data[6], 9);
    cr_assert_eq(data[9], 9);
    cr_assert_eq(data[10], 9);
    tensor_release(v);
    tensor_release(t);
}

Test(tensor_fill, scalar_and_empty)
{
    const uint64_t empty[1] = {0};
    const double value = 1.5;
    tensor_t *s = tensor_zeros(0, NULL, 0, DT_FLOAT64);
    tensor_t *e = tensor_new(1, empty, 1, DT_FLOAT64);
    double out = 0;

    cr_assert(tensor_fill(s, &value));
    cr_assert(tensor_get(s, NULL, 0, &out));
    cr_assert_eq(out, 1.5);
    cr_assert(tensor_fill(e, &value));
    tensor_release(s);
    tensor_release(e);
}

Test(tensor_fill, errors)
{
    const uint64_t shape[1] = {2};
    tensor_t *t = tensor_zeros(1, shape, 1, DT_INT32);

    cr_assert_not(tensor_fill(NULL, &shape));
    cr_assert_not(tensor_fill(t, NULL));
    cr_assert_str_eq(last_error(), "tensor_fill: value is NULL");
    tensor_release(t);
}

Test(tensor_offset, returns_the_view_offset)
{
    const uint64_t shape[1] = {4};
    const uint64_t vshape[1] = {2};
    const uint64_t vstrides[1] = {1};
    tensor_t *t = tensor_zeros(1, shape, 1, DT_INT32);
    tensor_t *v = tensor_view(t, 1, vshape, 1, vstrides, 2);

    cr_assert_eq(tensor_offset(t), 0);
    cr_assert_eq(tensor_offset(v), 2);
    clear_error();
    cr_assert_eq(tensor_offset(NULL), UINT64_MAX);
    cr_assert_str_eq(last_error(), "tensor_offset: tensor is not valid");
    tensor_release(v);
    tensor_release(t);
}

Test(tensor_const_data, points_at_the_first_element)
{
    const uint64_t shape[1] = {4};
    const uint64_t vshape[1] = {2};
    const uint64_t vstrides[1] = {1};
    tensor_t *t = tensor_zeros(1, shape, 1, DT_INT32);
    tensor_t *v = tensor_view(t, 1, vshape, 1, vstrides, 2);

    cr_assert_eq(tensor_const_data(t), storage_data(t->storage));
    cr_assert_eq(tensor_const_data(v),
        (char *)storage_data(t->storage) + 8);
    cr_assert_null(tensor_const_data(NULL));
    tensor_release(v);
    tensor_release(t);
}

Test(tensor_const_data, empty_tensor_has_no_data)
{
    const uint64_t shape[1] = {0};
    tensor_t *t = tensor_new(1, shape, 1, DT_INT32);

    cr_assert_null(tensor_const_data(t));
    tensor_release(t);
}
