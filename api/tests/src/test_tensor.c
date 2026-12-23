/*
** EPITECH PROJECT, 2026
** tensor_backend
** File description:
** tensor unit tests (tensor_get has its own file)
*/
#include "main.h"
#include <criterion/criterion.h>

/* Defined in release.c, not declared in any header. */
void *free_and_return_null(void *data);

#define CHECK_ERROR(call, expected, message)            \
    do {                                                \
        clear_error();                                  \
        cr_assert_eq(call, expected);                   \
        cr_assert_str_eq(last_error(), message);        \
    } while (0)

static tensor_t *new_i32(uint8_t ndim, const uint64_t *shape)
{
    tensor_t *t = tensor_new(ndim, shape, DT_INT32);

    cr_assert_not_null(t, "%s", last_error());
    return t;
}

Test(tensor, free_and_return_null_frees)
{
    cr_assert_null(free_and_return_null(malloc(8)));
    cr_assert_null(free_and_return_null(NULL));
}

/* ------------------------------------------------------------ tensor_new */

Test(tensor_new, layout)
{
    const uint64_t shape[3] = {2, 3, 4};
    tensor_t *t = new_i32(3, shape);

    cr_assert_eq(t->ndim, 3);
    cr_assert_eq(t->dtype, DT_INT32);
    cr_assert_eq(t->offset, 0);
    cr_assert_arr_eq(t->shape, shape, sizeof(shape));
    cr_assert_eq(t->strides[0], 12);
    cr_assert_eq(t->strides[1], 4);
    cr_assert_eq(t->strides[2], 1);
    cr_assert_eq(storage_nbytes(t->storage), 96);
    cr_assert_eq(storage_refcount(t->storage), 1);
    tensor_release(t);
}

Test(tensor_new, scalar)
{
    tensor_t *t = tensor_new(0, NULL, DT_FLOAT64);

    cr_assert_not_null(t);
    cr_assert_eq(t->ndim, 0);
    cr_assert_eq(storage_nbytes(t->storage), 8);
    tensor_release(t);
}

Test(tensor_new, empty)
{
    const uint64_t shape[3] = {2, 0, 3};
    tensor_t *t = new_i32(3, shape);

    cr_assert_eq(storage_nbytes(t->storage), 0);
    cr_assert_eq(t->strides[0], 3);
    cr_assert_eq(t->strides[1], 3);
    cr_assert_eq(t->strides[2], 1);
    tensor_release(t);
}

Test(tensor_new, every_dtype)
{
    const uint64_t shape[1] = {5};

    for (int d = 0; d < DT_COUNT; d++) {
        tensor_t *t = tensor_new(1, shape, (dtype_t)d);

        cr_assert_not_null(t);
        cr_assert_eq(storage_nbytes(t->storage), 5 * dtype_size(d));
        tensor_release(t);
    }
}

Test(tensor_new, invalid_arguments)
{
    const uint64_t shape[MAX_NDIM + 1] = {1, 1, 1, 1, 1, 1, 1, 1, 1};

    CHECK_ERROR(tensor_new(MAX_NDIM + 1, shape, DT_INT32), NULL,
        "tensor_new: invalid ndim or shape (ndim 9, shape set, max 8)");
    CHECK_ERROR(tensor_new(1, NULL, DT_INT32), NULL,
        "tensor_new: invalid ndim or shape (ndim 1, shape NULL, max 8)");
    CHECK_ERROR(tensor_new(1, shape, (dtype_t)DT_COUNT), NULL,
        "tensor_new: invalid dtype 6");
    CHECK_ERROR(tensor_new(1, shape, (dtype_t)-1), NULL,
        "tensor_new: invalid dtype -1");
}

Test(tensor_new, size_overflow)
{
    const uint64_t elements[2] = {UINT64_MAX / 2, 3};
    const uint64_t bytes[1] = {SIZE_MAX / 4};

    CHECK_ERROR(tensor_new(2, elements, DT_BOOL), NULL,
        "tensor_new: shape too large, size overflows");
    CHECK_ERROR(tensor_new(1, bytes, DT_FLOAT64), NULL,
        "tensor_new: shape too large, size overflows");
}

/* Every tensor that tensor_new accepts must be a valid one. */
Test(tensor_new, result_is_always_valid)
{
    const uint64_t shape[2] = {0, UINT64_MAX};
    tensor_t *t = tensor_new(2, shape, DT_BOOL);

    if (t)
        cr_assert(tensor_is_valid("tensor_is_valid", t), "%s", last_error());
    tensor_release(t);
}

/* -------------------------------------------------------- tensor_release */

Test(tensor_release, null_is_ignored)
{
    clear_error();
    tensor_release(NULL);
    cr_assert_str_empty(last_error());
}

Test(tensor_release, keeps_a_shared_storage)
{
    const uint64_t shape[1] = {4};
    tensor_t *t = new_i32(1, shape);
    storage_t *storage = t->storage;

    storage_retain(storage);
    tensor_release(t);
    cr_assert_eq(storage_refcount(storage), 1);
    storage_release(storage);
}

/* ------------------------------------------------------- tensor_is_valid */

Test(tensor_usable, flag_is_set_by_constructors)
{
    const uint64_t shape[2] = {2, 3};
    const uint64_t strides[2] = {3, 1};
    tensor_t *t = new_i32(2, shape);
    tensor_t *view = tensor_view(t, 2, shape, strides, 0);
    tensor_t *clone = tensor_clone(t);

    cr_assert(t->valid);
    cr_assert_not_null(view);
    cr_assert(view->valid);
    cr_assert_not_null(clone);
    cr_assert(clone->valid);
    tensor_release(clone);
    tensor_release(view);
    tensor_release(t);
}

Test(tensor_usable, error_messages)
{
    const uint64_t shape[1] = {4};
    tensor_t *t = new_i32(1, shape);

    CHECK_ERROR(tensor_usable("test", NULL), false, "test: tensor is NULL");
    t->valid = false;
    CHECK_ERROR(tensor_usable("test", t), false, "test: tensor is not valid");
    t->valid = true;
    cr_assert(tensor_usable("test", t));
    tensor_release(t);
}

Test(tensor_is_valid, new_tensors)
{
    const uint64_t shape[3] = {2, 3, 4};
    const uint64_t empty[2] = {4, 0};

    for (uint8_t ndim = 0; ndim <= 3; ndim++) {
        tensor_t *t = new_i32(ndim, shape);

        cr_assert(tensor_is_valid("tensor_is_valid", t), "ndim %u", ndim);
        tensor_release(t);
    }
    tensor_t *t = new_i32(2, empty);

    cr_assert(tensor_is_valid("tensor_is_valid", t));
    tensor_release(t);
}

Test(tensor_is_valid, size_one_dimension)
{
    const uint64_t shape[2] = {1, 3};
    tensor_t *t = new_i32(2, shape);

    cr_assert(tensor_is_valid("tensor_is_valid", t));
    tensor_release(t);
}

Test(tensor_is_valid, error_messages)
{
    const uint64_t shape[1] = {4};
    tensor_t *t = new_i32(1, shape);
    storage_t *storage = t->storage;

    CHECK_ERROR(tensor_is_valid("tensor_is_valid", NULL), false,
        "tensor_is_valid: tensor is NULL");
    t->ndim = MAX_NDIM + 1;
    CHECK_ERROR(tensor_is_valid("tensor_is_valid", t), false,
        "tensor_is_valid: ndim 9 is greater than 8");
    t->ndim = 1;
    t->dtype = (dtype_t)DT_COUNT;
    CHECK_ERROR(tensor_is_valid("tensor_is_valid", t), false, "tensor_is_valid: 6 dtype is invalid");
    t->dtype = DT_INT32;
    t->storage = NULL;
    CHECK_ERROR(tensor_is_valid("tensor_is_valid", t), false,
        "tensor_is_valid: storage is missing or released");
    t->storage = storage;
    t->shape[0] = 5;
    CHECK_ERROR(tensor_is_valid("tensor_is_valid", t), false,
        "tensor_is_valid: layout exceeds the storage (16 bytes)");
    t->shape[0] = 0;
    CHECK_ERROR(tensor_is_valid("tensor_is_valid", t), false,
        "tensor_is_valid: empty tensor with 16 bytes");
    t->shape[0] = 4;
    t->strides[0] = UINT64_MAX;
    CHECK_ERROR(tensor_is_valid("tensor_is_valid", t), false,
        "tensor_is_valid: layout overflows at dim 0");
    t->strides[0] = 1;
    tensor_release(t);
}

/* ---------------------------------------------- numel, shape and is_empty */

Test(tensor_numel, shapes)
{
    const uint64_t shape[3] = {2, 3, 4};
    const uint64_t empty[2] = {5, 0};
    const size_t expected[4] = {1, 2, 6, 24};

    for (uint8_t ndim = 0; ndim <= 3; ndim++) {
        tensor_t *t = new_i32(ndim, shape);

        cr_assert_eq(tensor_numel(t), expected[ndim]);
        tensor_release(t);
    }
    tensor_t *t = new_i32(2, empty);

    cr_assert_eq(tensor_numel(t), 0);
    tensor_release(t);
}

Test(tensor_numel, errors)
{
    tensor_t t = {.ndim = MAX_NDIM + 1};

    CHECK_ERROR(tensor_numel(NULL), 0, "tensor_numel: tensor is NULL");
    CHECK_ERROR(tensor_numel(&t), 0,
        "tensor_numel: ndim 9 is greater than 8");
    t.ndim = 2;
    t.shape[0] = SIZE_MAX / 2;
    t.shape[1] = 3;
    CHECK_ERROR(tensor_numel(&t), 0, "tensor_numel: numel overflow");
}

Test(tensor_shape, values)
{
    const uint64_t shape[2] = {7, 3};
    tensor_t *t = new_i32(2, shape);

    cr_assert_eq(tensor_shape(t), t->shape);
    cr_assert_arr_eq(tensor_shape(t), shape, sizeof(shape));
    tensor_release(t);
    CHECK_ERROR(tensor_shape(NULL), NULL, "tensor_shape: tensor is NULL");
}

Test(tensor_is_empty, shapes)
{
    const uint64_t full[2] = {2, 3};
    const uint64_t empty[2] = {2, 0};
    tensor_t *a = new_i32(2, full);
    tensor_t *b = new_i32(2, empty);
    tensor_t *c = new_i32(0, NULL);

    clear_error();
    cr_assert_not(tensor_is_empty(a));
    cr_assert(tensor_is_empty(b));
    cr_assert_not(tensor_is_empty(c));
    cr_assert_str_empty(last_error());
    tensor_release(a);
    tensor_release(b);
    tensor_release(c);
}

Test(tensor_is_empty, errors)
{
    tensor_t t = {.ndim = MAX_NDIM + 1};

    CHECK_ERROR(tensor_is_empty(NULL), false,
        "tensor_is_empty: tensor is NULL");
    CHECK_ERROR(tensor_is_empty(&t), false,
        "tensor_is_empty: ndim 9 is greater than 8");
}
