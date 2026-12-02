/*
** EPITECH PROJECT, 2026
** tensor_backend
** File description:
** tensor_empty, zeros, ones, full and from_data unit tests
*/
#include "main.h"
#include <criterion/criterion.h>

#define COUNT(a) (sizeof(a) / sizeof(*(a)))

static const uint64_t SHAPE[2] = {2, 3};

Test(tensor_zeros, every_dtype)
{
    for (int d = 0; d < DT_COUNT; d++){
        tensor_t *t = tensor_zeros(2, SHAPE, 2, (dtype_t)d);
        const unsigned char *data = NULL;

        cr_assert_not_null(t, "%s", last_error());
        data = storage_data(t->storage);
        for (size_t i = 0; i < storage_nbytes(t->storage); i++)
            cr_assert_eq(data[i], 0);
        tensor_release(t);
    }
}

Test(tensor_ones, every_dtype)
{
    const int64_t idx[2] = {1, 2};

    for (int d = 0; d < DT_COUNT; d++){
        tensor_t *t = tensor_ones(2, SHAPE, 2, (dtype_t)d);
        double dbl = 0;
        float flt = 0;
        int64_t i64 = 0;
        int32_t i32 = 0;
        uint8_t u8 = 0;

        cr_assert_not_null(t, "%s", last_error());
        if (d == DT_FLOAT64){
            cr_assert(tensor_get(t, idx, 2, &dbl));
            cr_assert_eq(dbl, 1.0);
        } else if (d == DT_FLOAT32){
            cr_assert(tensor_get(t, idx, 2, &flt));
            cr_assert_eq(flt, 1.0f);
        } else if (d == DT_INT64){
            cr_assert(tensor_get(t, idx, 2, &i64));
            cr_assert_eq(i64, 1);
        } else if (d == DT_INT32){
            cr_assert(tensor_get(t, idx, 2, &i32));
            cr_assert_eq(i32, 1);
        } else {
            cr_assert(tensor_get(t, idx, 2, &u8));
            cr_assert_eq(u8, 1);
        }
        tensor_release(t);
    }
}

Test(tensor_full, fills_every_element)
{
    const int32_t value = -7;
    tensor_t *t = tensor_full(2, SHAPE, 2, DT_INT32, &value);
    const int32_t *data = NULL;

    cr_assert_not_null(t, "%s", last_error());
    data = storage_data(t->storage);
    for (size_t i = 0; i < 6; i++)
        cr_assert_eq(data[i], -7);
    tensor_release(t);
}

Test(tensor_full, scalar_and_empty)
{
    const double value = 2.5;
    const uint64_t empty[2] = {0, 4};
    tensor_t *s = tensor_full(0, NULL, 0, DT_FLOAT64, &value);
    tensor_t *e = tensor_full(2, empty, 2, DT_FLOAT64, &value);
    double out = 0;

    cr_assert_not_null(s, "%s", last_error());
    cr_assert(tensor_get(s, NULL, 0, &out));
    cr_assert_eq(out, 2.5);
    cr_assert_not_null(e, "%s", last_error());
    cr_assert_eq(tensor_numel(e), 0);
    tensor_release(s);
    tensor_release(e);
}

Test(tensor_empty, same_as_tensor_new)
{
    tensor_t *t = tensor_empty(2, SHAPE, 2, DT_INT64);

    cr_assert_not_null(t);
    cr_assert_eq(storage_nbytes(t->storage), 48);
    cr_assert(tensor_is_contiguous(t));
    tensor_release(t);
}

Test(tensor_create, errors)
{
    const int32_t value = 1;

    cr_assert_null(tensor_zeros(9, SHAPE, 9, DT_INT32));
    cr_assert_str_eq(last_error(),
        "tensor_new: invalid ndim or shape (ndim 9, shape_len 9, max 8)");
    cr_assert_null(tensor_ones(2, NULL, 2, DT_INT32));
    cr_assert_null(tensor_full(2, SHAPE, 2, DT_INT32, NULL));
    cr_assert_str_eq(last_error(), "tensor_full: value is NULL");
    cr_assert_null(tensor_full(2, SHAPE, 2, (dtype_t)99, &value));
    cr_assert_null(tensor_empty(2, SHAPE, 1, DT_INT32));
}

Test(tensor_from_data, copies_the_data)
{
    int32_t src[6] = {1, 2, 3, 4, 5, 6};
    tensor_t *t = tensor_from_data(src, sizeof(src), 2, SHAPE, 2, DT_INT32);
    const int64_t idx[2] = {1, 0};
    int32_t out = 0;

    cr_assert_not_null(t, "%s", last_error());
    src[3] = 99;
    cr_assert(tensor_get(t, idx, 2, &out));
    cr_assert_eq(out, 4);
    tensor_release(t);
}

Test(tensor_from_data, empty_tensor)
{
    const uint64_t shape[1] = {0};
    tensor_t *t = tensor_from_data(NULL, 0, 1, shape, 1, DT_INT32);

    cr_assert_not_null(t, "%s", last_error());
    cr_assert_eq(tensor_numel(t), 0);
    tensor_release(t);
}

Test(tensor_from_data, errors)
{
    int32_t src[6] = {0};

    cr_assert_null(tensor_from_data(NULL, 24, 2, SHAPE, 2, DT_INT32));
    cr_assert_str_eq(last_error(),
        "tensor_from_data: data is NULL but 24 bytes announced");
    cr_assert_null(tensor_from_data(src, 20, 2, SHAPE, 2, DT_INT32));
    cr_assert_str_eq(last_error(),
        "tensor_from_data: 20 bytes given, tensor holds 24");
    cr_assert_null(tensor_from_data(src, 24, 9, SHAPE, 9, DT_INT32));
}
