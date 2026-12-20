/*
** EPITECH PROJECT, 2026
** tensor_backend
** File description:
** tensor_get unit tests
*/
#include "main.h"
#include <criterion/criterion.h>

#define COUNT(a) (sizeof(a) / sizeof(*(a)))
#define SENTINEL (-12345)

/* ---------------------------------------------------------------- helpers */

/* int32 tensor of any shape whose storage holds 0, 1, 2, ... */
static tensor_t *arange(uint8_t ndim, const uint64_t *shape)
{
    tensor_t *t = tensor_new(ndim, shape, ndim, DT_INT32);
    int32_t *values = NULL;
    size_t numel = 0;

    cr_assert_not_null(t, "%s", last_error());
    numel = tensor_numel(t);
    if (numel == 0)
        return t;
    values = malloc(numel * sizeof(*values));
    cr_assert_not_null(values);
    for (size_t i = 0; i < numel; i++)
        values[i] = (int32_t)i;
    cr_assert_eq(storage_copy_from(t->storage, values,
        numel * sizeof(*values)), 0);
    free(values);
    return t;
}

static tensor_t *arange_1d(uint64_t len)
{
    return arange(1, &len);
}

static void check_get(const tensor_t *t, const int64_t *indices,
    int32_t expected)
{
    int32_t out = SENTINEL;

    cr_assert(tensor_get(t, indices, t->ndim, &out), "read refused");
    cr_assert_eq(out, expected, "got %d, expected %d", out, expected);
}

/* A refused read must leave out untouched. */
static void check_refused(const tensor_t *t, const int64_t *indices,
    size_t len)
{
    int32_t out = SENTINEL;

    cr_assert_not(tensor_get(t, indices, len, &out), "read accepted");
    cr_assert_eq(out, SENTINEL, "out was modified");
}

/* Moves to the next index in row-major order, false after the last one. */
static bool next_index(const tensor_t *t, int64_t *indices)
{
    for (int i = t->ndim - 1; i >= 0; i--) {
        indices[i]++;
        if (indices[i] < (int64_t)t->shape[i])
            return true;
        indices[i] = 0;
    }
    return false;
}

/*
** Reads every element, with every mix of positive and negative indices, and
** compares with offset + sum(index * stride). The storage must be an arange.
*/
static void check_all_elements(const tensor_t *t)
{
    int64_t indices[MAX_NDIM] = {0};
    int64_t mixed[MAX_NDIM] = {0};

    do {
        uint64_t expected = t->offset;

        for (int i = 0; i < t->ndim; i++)
            expected += (uint64_t)indices[i] * t->strides[i];
        for (unsigned mask = 0; mask < (1u << t->ndim); mask++) {
            for (int i = 0; i < t->ndim; i++)
                mixed[i] = (mask >> i) & 1u
                    ? indices[i] - (int64_t)t->shape[i] : indices[i];
            check_get(t, mixed, (int32_t)expected);
        }
    } while (next_index(t, indices));
}

/* Each dimension, one step past both ends, other indices staying valid. */
static void check_all_bounds(const tensor_t *t)
{
    int64_t indices[MAX_NDIM] = {0};

    for (int i = 0; i < t->ndim; i++) {
        const int64_t size = (int64_t)t->shape[i];
        const int64_t bad[] = {size, size + 1, -size - 1, -size - 2,
            INT64_MAX, INT64_MIN};

        for (size_t k = 0; k < COUNT(bad); k++) {
            indices[i] = bad[k];
            check_refused(t, indices, t->ndim);
        }
        indices[i] = 0;
    }
}

/* -------------------------------------------------------------- reading */

Test(tensor_get, many_shapes)
{
    const struct {
        uint8_t ndim;
        uint64_t shape[MAX_NDIM];
    } cases[] = {
        {1, {2}}, {1, {7}}, {1, {100}},
        {2, {2, 3}}, {2, {3, 2}}, {2, {7, 11}},
        {3, {2, 3, 4}}, {3, {4, 3, 2}}, {3, {5, 5, 5}},
        {4, {2, 3, 4, 5}},
        {5, {2, 2, 3, 2, 2}},
        {6, {2, 2, 2, 2, 2, 2}},
        {MAX_NDIM, {2, 2, 2, 2, 2, 2, 2, 2}},
    };

    for (size_t i = 0; i < COUNT(cases); i++) {
        tensor_t *t = arange(cases[i].ndim, cases[i].shape);

        check_all_elements(t);
        check_all_bounds(t);
        tensor_release(t);
    }
}

/* Dimensions of size 1 are a classic source of divisions by zero. */
Test(tensor_get, single_element_1d)
{
    tensor_t *t = arange_1d(1);

    check_all_elements(t);
    check_all_bounds(t);
    tensor_release(t);
}

Test(tensor_get, size_one_first_dim)
{
    const uint64_t shape[2] = {1, 3};
    tensor_t *t = arange(2, shape);

    check_all_elements(t);
    check_all_bounds(t);
    tensor_release(t);
}

Test(tensor_get, size_one_last_dim)
{
    const uint64_t shape[2] = {3, 1};
    tensor_t *t = arange(2, shape);

    check_all_elements(t);
    check_all_bounds(t);
    tensor_release(t);
}

Test(tensor_get, all_dims_of_size_one)
{
    const uint64_t shape[MAX_NDIM] = {1, 1, 1, 1, 1, 1, 1, 1};
    tensor_t *t = arange(MAX_NDIM, shape);

    check_all_elements(t);
    check_all_bounds(t);
    tensor_release(t);
}

Test(tensor_get, scalar)
{
    tensor_t *t = arange(0, NULL);
    const int64_t unused[1] = {0};

    check_get(t, NULL, 0);
    check_get(t, unused, 0);
    check_refused(t, unused, 1);
    tensor_release(t);
}

Test(tensor_get, large_tensor_corners)
{
    const uint64_t shape[3] = {100, 100, 100};
    tensor_t *t = arange(3, shape);

    check_get(t, (int64_t[]){0, 0, 0}, 0);
    check_get(t, (int64_t[]){99, 99, 99}, 999999);
    check_get(t, (int64_t[]){-1, -1, -1}, 999999);
    check_get(t, (int64_t[]){-100, -100, -100}, 0);
    check_get(t, (int64_t[]){12, 34, 56}, 123456);
    check_all_bounds(t);
    tensor_release(t);
}

/* ---------------------------------------------------------------- dtypes */

#define CHECK_VALUES(dtype, ctype, ...)                                     \
    do {                                                                    \
        const ctype values[] = {__VA_ARGS__};                               \
        const uint64_t len = COUNT(values);                                 \
        tensor_t *t = tensor_new(1, &len, 1, dtype);                        \
                                                                            \
        cr_assert_not_null(t);                                              \
        cr_assert_eq(storage_copy_from(t->storage, values,                  \
            sizeof(values)), 0);                                            \
        for (int64_t i = 0; i < (int64_t)len; i++) {                        \
            ctype out[2];                                                   \
            ctype guard;                                                    \
                                                                            \
            memset(out, 0x5A, sizeof(out));                                 \
            memset(&guard, 0x5A, sizeof(guard));                            \
            cr_assert(tensor_get(t, &i, 1, out));                           \
            cr_assert_arr_eq(&out[0], &values[i], sizeof(ctype),            \
                "%s: element %ld", dtype_name(dtype), (long)i);             \
            cr_assert_arr_eq(&out[1], &guard, sizeof(ctype),                \
                "%s: wrote past the element", dtype_name(dtype));           \
        }                                                                   \
        tensor_release(t);                                                  \
    } while (0)

Test(tensor_get, bool_values)
{
    CHECK_VALUES(DT_BOOL, uint8_t, 0, 1, 1, 0);
}

Test(tensor_get, uint8_values)
{
    CHECK_VALUES(DT_UINT8, uint8_t, 0, 1, 127, 128, 255);
}

Test(tensor_get, int32_values)
{
    CHECK_VALUES(DT_INT32, int32_t, 0, 1, -1, INT32_MIN, INT32_MAX);
}

Test(tensor_get, int64_values)
{
    CHECK_VALUES(DT_INT64, int64_t, 0, -1, INT64_MIN, INT64_MAX,
        (int64_t)INT32_MAX + 1);
}

/* Compared byte by byte: NaN payloads and -0.0 must survive. */
Test(tensor_get, float32_values)
{
    CHECK_VALUES(DT_FLOAT32, float, 0.0f, -0.0f, 1.5f, -3.25f,
        1.0f / 0.0f, -1.0f / 0.0f, __builtin_nanf("0x1234"), 1e-45f, 3.4e38f);
}

Test(tensor_get, float64_values)
{
    CHECK_VALUES(DT_FLOAT64, double, 0.0, -0.0, 1.5, -3.25,
        1.0 / 0.0, -1.0 / 0.0, __builtin_nan("0x1234"), 5e-324, 1.7e308);
}

/* ----------------------------------------------------------------- views */
/* The layout is edited by hand, until tensor_view and friends exist. */

Test(tensor_get, offset)
{
    tensor_t *t = arange_1d(6);

    t->shape[0] = 3;
    t->offset = 2;
    check_all_elements(t);
    check_all_bounds(t);
    tensor_release(t);
}

Test(tensor_get, offset_on_last_element)
{
    tensor_t *t = arange_1d(6);

    t->shape[0] = 1;
    t->offset = 5;
    check_get(t, (int64_t[]){0}, 5);
    check_get(t, (int64_t[]){-1}, 5);
    tensor_release(t);
}

Test(tensor_get, scalar_with_offset)
{
    tensor_t *t = arange_1d(6);

    t->ndim = 0;
    t->offset = 4;
    check_get(t, NULL, 4);
    tensor_release(t);
}

Test(tensor_get, step_slice)
{
    tensor_t *t = arange_1d(10);

    t->shape[0] = 5;
    t->strides[0] = 2;
    t->offset = 1;
    check_all_elements(t);
    check_all_bounds(t);
    tensor_release(t);
}

Test(tensor_get, transposed)
{
    const uint64_t shape[2] = {2, 3};
    tensor_t *t = arange(2, shape);

    t->shape[0] = 3;
    t->shape[1] = 2;
    t->strides[0] = 1;
    t->strides[1] = 3;
    check_get(t, (int64_t[]){2, 0}, 2);
    check_get(t, (int64_t[]){0, 1}, 3);
    check_all_elements(t);
    check_all_bounds(t);
    tensor_release(t);
}

Test(tensor_get, zero_stride)
{
    tensor_t *t = arange_1d(4);

    t->shape[0] = 100;
    t->strides[0] = 0;
    t->offset = 3;
    check_all_elements(t);
    check_all_bounds(t);
    tensor_release(t);
}

Test(tensor_get, expanded_rows)
{
    tensor_t *t = arange_1d(3);

    t->ndim = 2;
    t->shape[0] = 5;
    t->shape[1] = 3;
    t->strides[0] = 0;
    t->strides[1] = 1;
    check_all_elements(t);
    check_all_bounds(t);
    tensor_release(t);
}

/* A dimension too big to exist in memory is legal when its stride is 0. */
Test(tensor_get, huge_expanded_dim)
{
    const int64_t size = (int64_t)1 << 62;
    tensor_t *t = arange_1d(2);

    t->shape[0] = (uint64_t)size;
    t->strides[0] = 0;
    t->offset = 1;
    check_get(t, (int64_t[]){0}, 1);
    check_get(t, (int64_t[]){size - 1}, 1);
    check_get(t, (int64_t[]){-1}, 1);
    check_get(t, (int64_t[]){-size}, 1);
    check_refused(t, (int64_t[]){size}, 1);
    check_refused(t, (int64_t[]){-size - 1}, 1);
    tensor_release(t);
}

static unsigned next_random(unsigned *seed)
{
    *seed = *seed * 1103515245u + 12345u;
    return (*seed >> 16) & 0x7FFFu;
}

/* Random shape, random dimension order, random gaps and offset. */
static void random_view(tensor_t *t, unsigned *seed, uint64_t capacity)
{
    int order[MAX_NDIM];
    uint64_t stride = 1;

    t->ndim = (uint8_t)(next_random(seed) % 6);
    for (int i = 0; i < t->ndim; i++) {
        t->shape[i] = 2 + next_random(seed) % 3;
        order[i] = i;
    }
    for (int i = t->ndim - 1; i > 0; i--) {
        int j = (int)(next_random(seed) % (unsigned)(i + 1));
        int tmp = order[i];

        order[i] = order[j];
        order[j] = tmp;
    }
    for (int i = 0; i < t->ndim; i++) {
        t->strides[order[i]] = stride;
        stride *= t->shape[order[i]] + next_random(seed) % 2;
    }
    t->offset = next_random(seed) % 16;
    cr_assert_lt(t->offset + stride, capacity);
}

/* Fixed seed: a failure is reproducible, the message gives the round. */
Test(tensor_get, random_views)
{
    const uint64_t capacity = 8192;
    tensor_t *t = arange_1d(capacity);
    unsigned seed = 42;

    for (int round = 0; round < 500; round++) {
        random_view(t, &seed, capacity);
        cr_assert(tensor_is_valid("test", t), "round %d", round);
        check_all_elements(t);
        check_all_bounds(t);
    }
    t->ndim = 1;
    tensor_release(t);
}

/* ---------------------------------------------------------- bad arguments */

Test(tensor_get, wrong_indices_len)
{
    const uint64_t shape[2] = {2, 3};
    const int64_t indices[MAX_NDIM + 1] = {0};
    const size_t lengths[] = {0, 1, 3, MAX_NDIM, MAX_NDIM + 1, SIZE_MAX,
        /* would match ndim if truncated to uint8_t */
        258};
    tensor_t *t = arange(2, shape);

    for (size_t i = 0; i < COUNT(lengths); i++)
        check_refused(t, indices, lengths[i]);
    tensor_release(t);
}

Test(tensor_get, null_arguments)
{
    const int64_t indices[1] = {0};
    tensor_t *t = arange_1d(4);

    check_refused(NULL, indices, 1);
    check_refused(NULL, NULL, 0);
    check_refused(t, NULL, 1);
    cr_assert_not(tensor_get(t, indices, 1, NULL));
    cr_assert_not(tensor_get(NULL, NULL, 0, NULL));
    tensor_release(t);
}

Test(tensor_get, empty_tensors)
{
    const uint64_t shapes[][3] = {
        {0, 2, 3}, {2, 0, 3}, {2, 3, 0}, {0, 0, 0}
    };
    const int64_t zeros[3] = {0, 0, 0};

    for (size_t i = 0; i < COUNT(shapes); i++) {
        tensor_t *t = tensor_new(3, shapes[i], 3, DT_INT32);

        cr_assert_not_null(t, "%s", last_error());
        check_refused(t, zeros, 3);
        tensor_release(t);
    }
}

/* ------------------------------------------------------- corrupted tensors */
/* Each one must be refused, without reading outside the storage. */

Test(tensor_get, layout_past_the_storage)
{
    const int64_t first[1] = {0};
    tensor_t *t = arange_1d(4);

    t->shape[0] = 5;
    check_refused(t, first, 1);
    t->shape[0] = 4;
    t->offset = 1;
    check_refused(t, first, 1);
    t->offset = 0;
    t->strides[0] = 2;
    check_refused(t, first, 1);
    tensor_release(t);
}

Test(tensor_get, huge_offset)
{
    const uint64_t offsets[] = {4, 1000, SIZE_MAX / 4 + 1,
        (uint64_t)INT64_MAX, UINT64_MAX - 1, UINT64_MAX};
    const int64_t first[1] = {0};
    tensor_t *t = arange_1d(4);

    t->shape[0] = 1;
    for (size_t i = 0; i < COUNT(offsets); i++) {
        t->offset = offsets[i];
        check_refused(t, first, 1);
    }
    tensor_release(t);
}

Test(tensor_get, huge_stride)
{
    const uint64_t strides[] = {1000, SIZE_MAX / 4, (uint64_t)INT64_MAX,
        UINT64_MAX / 2 + 1, UINT64_MAX};
    const int64_t indices[][1] = {{0}, {1}, {3}};
    tensor_t *t = arange_1d(4);

    for (size_t i = 0; i < COUNT(strides); i++) {
        t->strides[0] = strides[i];
        for (size_t k = 0; k < COUNT(indices); k++)
            check_refused(t, indices[k], 1);
    }
    tensor_release(t);
}

Test(tensor_get, invalid_ndim)
{
    const int64_t indices[MAX_NDIM + 1] = {0};
    tensor_t *t = arange_1d(4);

    t->ndim = MAX_NDIM + 1;
    check_refused(t, indices, MAX_NDIM + 1);
    t->ndim = UINT8_MAX;
    check_refused(t, indices, UINT8_MAX);
    t->ndim = 1;
    tensor_release(t);
}

Test(tensor_get, invalid_dtype)
{
    const int64_t first[1] = {0};
    tensor_t *t = arange_1d(4);

    t->dtype = (dtype_t)DT_COUNT;
    check_refused(t, first, 1);
    t->dtype = (dtype_t)-1;
    check_refused(t, first, 1);
    t->dtype = DT_INT32;
    tensor_release(t);
}

/* Reading 8-byte elements in a storage made for 4-byte ones. */
Test(tensor_get, dtype_too_wide_for_storage)
{
    const int64_t first[1] = {0};
    tensor_t *t = arange_1d(4);

    t->dtype = DT_INT64;
    check_refused(t, first, 1);
    t->dtype = DT_INT32;
    tensor_release(t);
}

Test(tensor_get, missing_storage)
{
    const int64_t first[1] = {0};
    tensor_t *t = arange_1d(4);
    storage_t *storage = t->storage;

    t->storage = NULL;
    check_refused(t, first, 1);
    t->storage = storage;
    tensor_release(t);
}

/* ------------------------------------------------------------ no side effect */

Test(tensor_get, modifies_nothing)
{
    const uint64_t shape[2] = {2, 3};
    const int64_t indices[2] = {-1, -2};
    tensor_t *t = arange(2, shape);
    tensor_t before = *t;
    int32_t data_before[6];
    int32_t data_after[6];
    int32_t out = 0;

    cr_assert_eq(storage_copy_to(t->storage, data_before, 24), 0);
    cr_assert(tensor_get(t, indices, 2, &out));
    cr_assert_eq(out, 4);
    check_refused(t, (int64_t[]){5, 0}, 2);
    cr_assert_eq(storage_copy_to(t->storage, data_after, 24), 0);
    cr_assert_arr_eq(data_after, data_before, 24);
    cr_assert_arr_eq(t, &before, sizeof(before));
    cr_assert_eq(indices[0], -1);
    cr_assert_eq(indices[1], -2);
    cr_assert_eq(storage_refcount(t->storage), 1);
    tensor_release(t);
}

Test(tensor_get, shared_storage)
{
    const uint64_t shape[1] = {4};
    tensor_t *base = arange(1, shape);
    tensor_t view = *base;

    storage_retain(view.storage);
    view.shape[0] = 2;
    view.offset = 2;
    check_get(&view, (int64_t[]){0}, 2);
    tensor_release(base);
    check_get(&view, (int64_t[]){1}, 3);
    storage_release(view.storage);
}

/* --------------------------------------------------------- error messages */

static void check_message(const tensor_t *t, const int64_t *indices,
    size_t len, const char *message)
{
    clear_error();
    check_refused(t, indices, len);
    cr_assert_str_eq(last_error(), message);
}

Test(tensor_get, error_messages)
{
    const uint64_t shape[2] = {2, 3};
    const uint64_t empty_shape[1] = {0};
    const int64_t zeros[2] = {0, 0};
    tensor_t *t = arange(2, shape);
    tensor_t *empty = tensor_new(1, empty_shape, 1, DT_INT32);

    clear_error();
    cr_assert_not(tensor_get(t, zeros, 2, NULL));
    cr_assert_str_eq(last_error(), "tensor_get: out is NULL");
    check_message(NULL, zeros, 2, "tensor_get: tensor is NULL");
    check_message(empty, zeros, 1, "tensor_get: tensor is empty");
    check_message(t, NULL, 2, "tensor_get: 2 indices given, tensor has 2 dims (or indices is NULL)");
    check_message(t, zeros, 1, "tensor_get: 1 indices given, tensor has 2 dims (or indices is NULL)");
    check_message(t, (int64_t[]){0, 3}, 2,
        "tensor_get: index 3 out of range for dim 1 of size 3");
    check_message(t, (int64_t[]){-3, 0}, 2,
        "tensor_get: index -3 out of range for dim 0 of size 2");
    tensor_release(t);
    tensor_release(empty);
}

Test(tensor_get, success_sets_no_error)
{
    tensor_t *t = arange_1d(4);

    clear_error();
    check_get(t, (int64_t[]){-1}, 3);
    cr_assert_str_empty(last_error());
    tensor_release(t);
}

/* -------------------------------------------------------- tensor_position */

Test(tensor_position, negative_indices_and_errors)
{
    tensor_t *t = arange_1d(4);
    size_t offset = 99;

    cr_assert(tensor_position("test", t, (int64_t[]){-1}, 1, &offset));
    cr_assert_eq(offset, 3 * dtype_size(t->dtype));
    cr_assert(tensor_position("test", t, (int64_t[]){0}, 1, &offset));
    cr_assert_eq(offset, 0);
    offset = 99;
    clear_error();
    cr_assert_not(tensor_position("test", t, (int64_t[]){4}, 1, &offset));
    cr_assert_eq(offset, 99, "offset must not change on error");
    cr_assert_str_eq(last_error(), "test: index 4 out of range for dim 0 of size 4");
    cr_assert_not(tensor_position("test", NULL, (int64_t[]){0}, 1, &offset));
    cr_assert_str_eq(last_error(), "test: tensor is NULL");
    tensor_release(t);
}
