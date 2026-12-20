/*
** EPITECH PROJECT, 2026
** tensor_backend
** File description:
** tensor_set unit tests
*/
#include "main.h"
#include <criterion/criterion.h>

#define COUNT(a) (sizeof(a) / sizeof(*(a)))

static tensor_t *new_i32(uint8_t ndim, const uint64_t *shape)
{
    tensor_t *t = tensor_new(ndim, shape, ndim, DT_INT32);

    cr_assert_not_null(t, "%s", last_error());
    if (storage_data(t->storage))
        memset(storage_data(t->storage), 0, storage_nbytes(t->storage));
    return t;
}

static void check_set(tensor_t *t, const int64_t *indices, int32_t value)
{
    int32_t out = -1;

    cr_assert(tensor_set(t, indices, t->ndim, &value), "%s", last_error());
    cr_assert(tensor_get(t, indices, t->ndim, &out));
    cr_assert_eq(out, value);
}

/* A refused write must leave the whole storage as it was. */
static void check_refused(tensor_t *t, const int64_t *indices, size_t len,
    const char *message)
{
    size_t nbytes = storage_nbytes(t->storage);
    unsigned char *before = malloc(nbytes ? nbytes : 1);
    int32_t value = 777;

    cr_assert_not_null(before);
    memcpy(before, storage_data(t->storage), nbytes);
    clear_error();
    cr_assert_not(tensor_set(t, indices, len, &value));
    if (message)
        cr_assert_str_eq(last_error(), message);
    cr_assert_arr_eq(storage_data(t->storage), before, nbytes);
    free(before);
}

Test(tensor_set, every_element_2d)
{
    const uint64_t shape[2] = {3, 4};
    tensor_t *t = new_i32(2, shape);

    for (int64_t i = 0; i < 3; i++)
        for (int64_t j = 0; j < 4; j++)
            check_set(t, (int64_t[]){i, j}, (int32_t)(10 * i + j + 1));
    for (int64_t i = 0; i < 3; i++)
        for (int64_t j = 0; j < 4; j++) {
            int32_t out = 0;

            cr_assert(tensor_get(t, (int64_t[]){i, j}, 2, &out));
            cr_assert_eq(out, (int32_t)(10 * i + j + 1), "kept after others");
        }
    tensor_release(t);
}

Test(tensor_set, writes_only_one_element)
{
    const uint64_t shape[2] = {2, 3};
    tensor_t *t = new_i32(2, shape);
    int32_t value = 9;
    int32_t *data = NULL;

    cr_assert(tensor_set(t, (int64_t[]){1, 1}, 2, &value));
    data = storage_data(t->storage);
    for (int i = 0; i < 6; i++)
        cr_assert_eq(data[i], i == 4 ? 9 : 0, "element %d", i);
    tensor_release(t);
}

Test(tensor_set, negative_indices)
{
    const uint64_t shape[2] = {2, 3};
    tensor_t *t = new_i32(2, shape);
    int32_t value = 5;
    int32_t *data = NULL;

    cr_assert(tensor_set(t, (int64_t[]){-1, -1}, 2, &value));
    data = storage_data(t->storage);
    cr_assert_eq(data[5], 5);
    cr_assert(tensor_set(t, (int64_t[]){-2, -3}, 2, &value));
    cr_assert_eq(data[0], 5);
    tensor_release(t);
}

Test(tensor_set, scalar)
{
    tensor_t *t = new_i32(0, NULL);
    int32_t value = 42;
    int32_t out = 0;

    cr_assert(tensor_set(t, NULL, 0, &value));
    cr_assert(tensor_get(t, NULL, 0, &out));
    cr_assert_eq(out, 42);
    tensor_release(t);
}

#define CHECK_DTYPE(dtype, ctype, ...)                                      \
    do {                                                                    \
        const ctype values[] = {__VA_ARGS__};                               \
        const uint64_t len = COUNT(values);                                 \
        tensor_t *t = tensor_new(1, &len, 1, dtype);                        \
                                                                            \
        cr_assert_not_null(t);                                              \
        memset(storage_data(t->storage), 0xCC, storage_nbytes(t->storage)); \
        for (int64_t i = 0; i < (int64_t)len; i++)                          \
            cr_assert(tensor_set(t, &i, 1, &values[i]));                    \
        cr_assert_arr_eq(storage_data(t->storage), values, sizeof(values),  \
            "%s", dtype_name(dtype));                                       \
        tensor_release(t);                                                  \
    } while (0)

Test(tensor_set, bool_values) { CHECK_DTYPE(DT_BOOL, uint8_t, 0, 1, 1, 0); }
Test(tensor_set, uint8_values) { CHECK_DTYPE(DT_UINT8, uint8_t, 0, 127, 255); }
Test(tensor_set, int32_values)
{
    CHECK_DTYPE(DT_INT32, int32_t, 0, -1, INT32_MIN, INT32_MAX);
}
Test(tensor_set, int64_values)
{
    CHECK_DTYPE(DT_INT64, int64_t, 0, -1, INT64_MIN, INT64_MAX);
}
Test(tensor_set, float32_values)
{
    CHECK_DTYPE(DT_FLOAT32, float, 0.0f, -0.0f, 1.5f, __builtin_nanf("0x1234"));
}
Test(tensor_set, float64_values)
{
    CHECK_DTYPE(DT_FLOAT64, double, 0.0, -0.0, 1.5, __builtin_nan("0x1234"));
}

Test(tensor_set, size_one_dimension)
{
    const uint64_t shape[2] = {1, 3};
    tensor_t *t = new_i32(2, shape);

    check_set(t, (int64_t[]){0, 2}, 8);
    check_set(t, (int64_t[]){-1, -3}, 7);
    tensor_release(t);
}

Test(tensor_set, out_of_bounds)
{
    const uint64_t shape[2] = {2, 3};
    tensor_t *t = new_i32(2, shape);

    check_refused(t, (int64_t[]){2, 0}, 2,
        "tensor_set: index 2 out of range for dim 0 of size 2");
    check_refused(t, (int64_t[]){0, 3}, 2,
        "tensor_set: index 3 out of range for dim 1 of size 3");
    check_refused(t, (int64_t[]){-3, 0}, 2,
        "tensor_set: index -3 out of range for dim 0 of size 2");
    check_refused(t, (int64_t[]){INT64_MAX, 0}, 2, NULL);
    check_refused(t, (int64_t[]){0, INT64_MIN}, 2, NULL);
    tensor_release(t);
}

Test(tensor_set, bad_arguments)
{
    const uint64_t shape[2] = {2, 3};
    const int64_t zeros[2] = {0, 0};
    int32_t value = 1;
    tensor_t *t = new_i32(2, shape);

    check_refused(t, zeros, 1, "tensor_set: 1 indices given, tensor has 2 dims (or indices is NULL)");
    check_refused(t, zeros, 3, "tensor_set: 3 indices given, tensor has 2 dims (or indices is NULL)");
    check_refused(t, zeros, SIZE_MAX, NULL);
    check_refused(t, NULL, 2, "tensor_set: 2 indices given, tensor has 2 dims (or indices is NULL)");
    clear_error();
    cr_assert_not(tensor_set(t, zeros, 2, NULL));
    cr_assert_str_eq(last_error(), "tensor_set: value is NULL");
    clear_error();
    cr_assert_not(tensor_set(NULL, zeros, 2, &value));
    cr_assert_str_eq(last_error(), "tensor_set: tensor is NULL");
    tensor_release(t);
}

Test(tensor_set, empty_tensor)
{
    const uint64_t shape[2] = {2, 0};
    tensor_t *t = tensor_new(2, shape, 2, DT_INT32);
    int32_t value = 1;

    cr_assert_not_null(t);
    clear_error();
    cr_assert_not(tensor_set(t, (int64_t[]){0, 0}, 2, &value));
    cr_assert_str_eq(last_error(), "tensor_set: tensor is empty");
    tensor_release(t);
}

Test(tensor_set, invalid_layout_is_refused)
{
    const uint64_t shape[1] = {4};
    tensor_t *t = new_i32(1, shape);

    t->shape[0] = 5;
    check_refused(t, (int64_t[]){0}, 1, NULL);
    t->shape[0] = 4;
    t->offset = UINT64_MAX;
    check_refused(t, (int64_t[]){0}, 1, NULL);
    t->offset = 0;
    t->strides[0] = UINT64_MAX;
    check_refused(t, (int64_t[]){1}, 1, NULL);
    t->strides[0] = 1;
    tensor_release(t);
}

Test(tensor_set, view_with_offset_and_stride)
{
    const uint64_t shape[1] = {10};
    tensor_t *t = new_i32(1, shape);
    int32_t value = 1;
    int32_t *data = NULL;

    t->shape[0] = 4;
    t->strides[0] = 2;
    t->offset = 1;
    for (int64_t i = 0; i < 4; i++)
        cr_assert(tensor_set(t, &i, 1, &value));
    data = storage_data(t->storage);
    for (int i = 0; i < 10; i++)
        cr_assert_eq(data[i], (i % 2 == 1 && i <= 7) ? 1 : 0, "element %d", i);
    tensor_release(t);
}

Test(tensor_set, shared_storage_is_seen_by_the_other_tensor)
{
    const uint64_t shape[1] = {4};
    tensor_t *base = new_i32(1, shape);
    tensor_t view = *base;
    int32_t value = 6;
    int32_t out = 0;

    storage_retain(view.storage);
    view.shape[0] = 2;
    view.offset = 2;
    cr_assert(tensor_set(&view, (int64_t[]){1}, 1, &value));
    cr_assert(tensor_get(base, (int64_t[]){3}, 1, &out));
    cr_assert_eq(out, 6);
    storage_release(view.storage);
    tensor_release(base);
}

/* The value may live inside the tensor itself. */
Test(tensor_set, value_inside_the_same_storage)
{
    const uint64_t shape[1] = {4};
    tensor_t *t = new_i32(1, shape);
    int32_t *data = storage_data(t->storage);

    data[2] = 33;
    cr_assert(tensor_set(t, (int64_t[]){0}, 1, &data[2]));
    cr_assert(tensor_set(t, (int64_t[]){2}, 1, &data[2]));
    cr_assert_eq(data[0], 33);
    cr_assert_eq(data[2], 33);
    tensor_release(t);
}

Test(tensor_set, success_sets_no_error)
{
    const uint64_t shape[1] = {2};
    tensor_t *t = new_i32(1, shape);
    int32_t value = 1;

    clear_error();
    cr_assert(tensor_set(t, (int64_t[]){0}, 1, &value));
    cr_assert_str_empty(last_error());
    tensor_release(t);
}
