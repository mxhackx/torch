/*
** EPITECH PROJECT, 2026
** tensor_backend
** File description:
** storage unit tests
*/
#include "main.h"
#include <criterion/criterion.h>

/* White-box checks need the layout of storage_t. */
#include "../../src/storage/include/struct.h"

/* Lets malloc fail by returning NULL instead of aborting under ASan. */
const char *__asan_default_options(void)
{
    return "allocator_may_return_null=1";
}

#define CHECK_ERROR(call, expected, message)            \
    do {                                                \
        clear_error();                                  \
        cr_assert_eq(call, expected);                   \
        cr_assert_str_eq(last_error(), message);        \
    } while (0)

static storage_t *filled(size_t nbytes, unsigned char val)
{
    storage_t *s = storage_new(nbytes);

    cr_assert_not_null(s);
    cr_assert_eq(storage_fill(s, val), 0);
    return s;
}

static void check_bytes(const storage_t *s, unsigned char val)
{
    const unsigned char *data = s->data;

    for (size_t i = 0; i < s->nbytes; i++)
        cr_assert_eq(data[i], val, "byte %zu", i);
}

Test(storage, new_and_accessors)
{
    storage_t *s = storage_new(16);

    cr_assert_not_null(s);
    cr_assert_not_null(storage_data(s));
    cr_assert_eq(storage_nbytes(s), 16);
    cr_assert_eq(storage_refcount(s), 1);
    cr_assert(storage_is_allocated(s));
    cr_assert_not(storage_is_empty(s));
    storage_release(s);
}

Test(storage, new_empty)
{
    storage_t *s = storage_new(0);

    cr_assert_not_null(s);
    cr_assert_null(storage_data(s));
    cr_assert_eq(storage_nbytes(s), 0);
    cr_assert_not(storage_is_allocated(s));
    cr_assert(storage_is_empty(s));
    cr_assert_eq(storage_zero(s), 0);
    cr_assert_eq(storage_fill(s, 1), 0);
    storage_release(s);
}

Test(storage, null_arguments)
{
    char buf[4] = {0};

    storage_retain(NULL);
    storage_release(NULL);
    storage_free(NULL);
    cr_assert_eq(storage_zero(NULL), -1);
    cr_assert_eq(storage_fill(NULL, 1), -1);
    cr_assert_null(storage_data(NULL));
    cr_assert_eq(storage_nbytes(NULL), 0);
    cr_assert_eq(storage_refcount(NULL), 0);
    cr_assert_not(storage_is_allocated(NULL));
    cr_assert(storage_is_empty(NULL));
    cr_assert_eq(storage_copy_from(NULL, buf, 4), -1);
    cr_assert_eq(storage_copy_to(NULL, buf, 4), -1);
    cr_assert_eq(storage_copy(NULL, NULL), -1);
    cr_assert_null(storage_clone(NULL));
    cr_assert_eq(storage_swap(NULL, NULL), -1);
    cr_assert_eq(storage_resize(NULL, 4), -1);
}

Test(storage, retain_release)
{
    storage_t *s = storage_new(8);

    storage_retain(s);
    cr_assert_eq(storage_refcount(s), 2);
    storage_release(s);
    cr_assert_eq(storage_refcount(s), 1);
    storage_release(s);
}

Test(storage, retain_saturates)
{
    storage_t *s = storage_new(8);

    s->refcount = SIZE_MAX;
    storage_retain(s);
    cr_assert_eq(storage_refcount(s), SIZE_MAX);
    storage_free(s);
}

Test(storage, fill_and_zero)
{
    storage_t *s = filled(32, 0xAB);

    check_bytes(s, 0xAB);
    cr_assert_eq(storage_zero(s), 0);
    check_bytes(s, 0);
    storage_release(s);
}

Test(storage, copy_from_and_to)
{
    const char src[4] = {1, 2, 3, 4};
    char dst[4] = {0};
    storage_t *s = storage_new(4);

    cr_assert_eq(storage_copy_from(s, src, 4), 0);
    cr_assert_eq(storage_copy_to(s, dst, 4), 0);
    cr_assert_arr_eq(dst, src, 4);
    cr_assert_eq(storage_copy_from(s, src, 5), -1);
    cr_assert_eq(storage_copy_to(s, dst, 5), -1);
    cr_assert_eq(storage_copy_from(s, NULL, 4), -1);
    cr_assert_eq(storage_copy_to(s, NULL, 4), -1);
    cr_assert_eq(storage_copy_from(s, NULL, 0), 0);
    cr_assert_eq(storage_copy_to(s, NULL, 0), 0);
    storage_release(s);
}

Test(storage, copy)
{
    storage_t *src = filled(8, 7);
    storage_t *dst = filled(8, 0);
    storage_t *other = filled(4, 0);

    cr_assert_eq(storage_copy(dst, src), 0);
    check_bytes(dst, 7);
    cr_assert_eq(storage_copy(src, src), 0);
    cr_assert_eq(storage_copy(other, src), -1);
    check_bytes(other, 0);
    storage_release(src);
    storage_release(dst);
    storage_release(other);
}

Test(storage, clone_is_independent)
{
    storage_t *s = filled(8, 7);
    storage_t *clone = NULL;

    storage_retain(s);
    clone = storage_clone(s);
    cr_assert_not_null(clone);
    cr_assert_neq(clone->data, s->data);
    cr_assert_eq(storage_nbytes(clone), 8);
    cr_assert_eq(storage_refcount(clone), 1);
    storage_fill(s, 9);
    check_bytes(clone, 7);
    storage_release(clone);
    storage_release(s);
    storage_release(s);
}

Test(storage, clone_empty)
{
    storage_t *s = storage_new(0);
    storage_t *clone = storage_clone(s);

    cr_assert_not_null(clone);
    cr_assert(storage_is_empty(clone));
    storage_release(clone);
    storage_release(s);
}

Test(storage, swap)
{
    storage_t *a = filled(4, 1);
    storage_t *b = filled(8, 2);

    storage_retain(a);
    cr_assert_eq(storage_swap(a, b), 0);
    cr_assert_eq(storage_nbytes(a), 8);
    cr_assert_eq(storage_nbytes(b), 4);
    check_bytes(a, 2);
    check_bytes(b, 1);
    cr_assert_eq(storage_refcount(a), 2);
    cr_assert_eq(storage_refcount(b), 1);
    cr_assert_eq(storage_swap(a, a), 0);
    storage_release(a);
    storage_release(a);
    storage_release(b);
}

Test(storage, resize)
{
    storage_t *s = filled(4, 5);

    cr_assert_eq(storage_resize(s, 4), 0);
    cr_assert_eq(storage_resize(s, 64), 0);
    cr_assert_eq(storage_nbytes(s), 64);
    for (size_t i = 0; i < 4; i++)
        cr_assert_eq(((unsigned char *)s->data)[i], 5);
    cr_assert_eq(storage_resize(s, 2), 0);
    cr_assert_eq(storage_nbytes(s), 2);
    check_bytes(s, 5);
    cr_assert_eq(storage_resize(s, 0), 0);
    cr_assert_null(storage_data(s));
    cr_assert_eq(storage_resize(s, 8), 0);
    cr_assert(storage_is_allocated(s));
    storage_release(s);
}

Test(storage, resize_refuses_shared)
{
    storage_t *s = storage_new(4);

    storage_retain(s);
    cr_assert_eq(storage_resize(s, 8), -1);
    cr_assert_eq(storage_nbytes(s), 4);
    storage_release(s);
    storage_release(s);
}

Test(storage, inconsistent_state)
{
    char buf[4] = {0};
    storage_t broken = {.data = NULL, .nbytes = 4, .refcount = 1};
    storage_t *other = filled(4, 0);

    cr_assert_not(storage_is_allocated(&broken));
    cr_assert_eq(storage_zero(&broken), -1);
    cr_assert_eq(storage_fill(&broken, 1), -1);
    cr_assert_eq(storage_copy_from(&broken, buf, 4), -1);
    cr_assert_eq(storage_copy_to(&broken, buf, 4), -1);
    cr_assert_eq(storage_copy(&broken, other), -1);
    cr_assert_eq(storage_copy(other, &broken), -1);
    cr_assert_eq(storage_resize(&broken, 8), -1);
    cr_assert_null(storage_clone(&broken));
    storage_release(other);
}

Test(storage, const_data)
{
    storage_t *s = filled(4, 3);

    cr_assert_eq(storage_const_data(s), storage_data(s));
    storage_release(s);
}

Test(storage, release_already_released)
{
    storage_t s = {.data = NULL, .nbytes = 0, .refcount = 0};

    clear_error();
    storage_release(&s);
    cr_assert_str_eq(last_error(),
        "storage_release: storage already released");
}

Test(storage, allocation_failures)
{
    const size_t huge = SIZE_MAX / 2;
    storage_t *s = filled(4, 7);

    clear_error();
    cr_assert_null(storage_new(huge));
    cr_assert_not_null(strstr(last_error(), "storage_new: cannot allocate"));
    cr_assert_eq(storage_resize(s, huge), -1);
    cr_assert_not_null(strstr(last_error(), "storage_resize: cannot allocate"));
    cr_assert_eq(storage_nbytes(s), 4);
    check_bytes(s, 7);
    storage_release(s);
}

Test(storage, error_messages_null)
{
    char buf[4] = {0};

    CHECK_ERROR(storage_zero(NULL), -1, "storage_zero: storage is NULL");
    CHECK_ERROR(storage_fill(NULL, 0), -1, "storage_fill: storage is NULL");
    CHECK_ERROR(storage_data(NULL), NULL, "storage_data: storage is NULL");
    CHECK_ERROR(storage_const_data(NULL), NULL,
        "storage_const_data: storage is NULL");
    CHECK_ERROR(storage_nbytes(NULL), 0, "storage_nbytes: storage is NULL");
    CHECK_ERROR(storage_refcount(NULL), 0,
        "storage_refcount: storage is NULL");
    CHECK_ERROR(storage_copy_from(NULL, buf, 4), -1,
        "storage_copy_from: storage is NULL");
    CHECK_ERROR(storage_copy_to(NULL, buf, 4), -1,
        "storage_copy_to: storage is NULL");
    CHECK_ERROR(storage_copy(NULL, NULL), -1,
        "storage_copy: storage is NULL");
    CHECK_ERROR(storage_clone(NULL), NULL, "storage_clone: storage is NULL");
    CHECK_ERROR(storage_swap(NULL, NULL), -1,
        "storage_swap: storage is NULL");
    CHECK_ERROR(storage_resize(NULL, 1), -1,
        "storage_resize: storage is NULL");
}

Test(storage, error_messages_causes)
{
    char buf[8] = {0};
    storage_t *a = filled(4, 0);
    storage_t *b = filled(8, 0);

    CHECK_ERROR(storage_copy_from(a, buf, 8), -1,
        "storage_copy_from: 8 bytes requested, storage holds 4");
    CHECK_ERROR(storage_copy_to(a, buf, 8), -1,
        "storage_copy_to: 8 bytes requested, storage holds 4");
    CHECK_ERROR(storage_copy_from(a, NULL, 4), -1,
        "storage_copy_from: src is NULL");
    CHECK_ERROR(storage_copy_to(a, NULL, 4), -1,
        "storage_copy_to: dst is NULL");
    CHECK_ERROR(storage_copy(a, b), -1,
        "storage_copy: size mismatch (4 and 8 bytes)");
    storage_retain(a);
    CHECK_ERROR(storage_resize(a, 16), -1,
        "storage_resize: storage is shared (refcount 2)");
    storage_release(a);
    storage_release(a);
    storage_release(b);
}

Test(storage, success_sets_no_error)
{
    storage_t *s = NULL;

    clear_error();
    s = filled(8, 1);
    cr_assert_eq(storage_zero(s), 0);
    cr_assert_eq(storage_resize(s, 16), 0);
    storage_retain(NULL);
    storage_release(NULL);
    storage_release(s);
    cr_assert_str_empty(last_error());
}

Test(storage_set, writes_at_an_offset)
{
    storage_t *s = filled(8, 0);
    const unsigned char val[2] = {7, 9};
    const unsigned char *data = s->data;

    cr_assert_eq(storage_set(s, val, 3, 2), 0, "%s", last_error());
    cr_assert_eq(data[2], 0);
    cr_assert_eq(data[3], 7);
    cr_assert_eq(data[4], 9);
    cr_assert_eq(data[5], 0);
    cr_assert_eq(storage_set(s, val, 6, 2), 0);
    storage_release(s);
}

Test(storage_set, errors)
{
    storage_t *s = filled(4, 0);
    const char val = 1;

    CHECK_ERROR(storage_set(NULL, &val, 0, 1), -1,
        "storage_set: storage is NULL");
    CHECK_ERROR(storage_set(s, &val, 4, 1), -1,
        "storage_set: 1 bytes at offset 4 do not fit, storage holds 4");
    CHECK_ERROR(storage_set(s, &val, 0, 5), -1,
        "storage_set: 5 bytes at offset 0 do not fit, storage holds 4");
    CHECK_ERROR(storage_set(s, NULL, 0, 1), -1,
        "storage_set: value must be non-null");
    storage_release(s);
}

Test(storage_fill_value, repeats_the_pattern)
{
    storage_t *s = filled(10, 0);
    const int16_t val = 0x0102;
    const unsigned char *data = s->data;

    cr_assert_eq(storage_fill_value(s, &val, 0, 2), 0, "%s", last_error());
    for (size_t i = 0; i < 10; i += 2){
        cr_assert_eq(data[i], 0x02);
        cr_assert_eq(data[i + 1], 0x01);
    }
    storage_release(s);
}

Test(storage_fill_value, starts_at_the_offset)
{
    storage_t *s = filled(6, 0);
    const unsigned char val = 5;
    const unsigned char *data = s->data;

    cr_assert_eq(storage_fill_value(s, &val, 2, 1), 0);
    cr_assert_eq(data[1], 0);
    for (size_t i = 2; i < 6; i++)
        cr_assert_eq(data[i], 5);
    storage_release(s);
}

Test(storage_fill_value, empty_storage_is_accepted)
{
    storage_t *s = storage_new(0);
    const char val = 1;

    cr_assert_eq(storage_fill_value(s, &val, 0, 4), 0, "%s", last_error());
    storage_release(s);
}

Test(storage_fill_value, errors)
{
    storage_t *s = filled(4, 0);
    const char val = 1;

    CHECK_ERROR(storage_fill_value(NULL, &val, 0, 1), -1,
        "storage_fill_value: storage is NULL");
    CHECK_ERROR(storage_fill_value(s, &val, 0, 0), -1,
        "storage_fill_value: 0 bytes at offset 0 do not fit, storage holds 4");
    CHECK_ERROR(storage_fill_value(s, &val, 0, 8), -1,
        "storage_fill_value: 8 bytes at offset 0 do not fit, storage holds 4");
    CHECK_ERROR(storage_fill_value(s, &val, 4, 1), -1,
        "storage_fill_value: 1 bytes at offset 4 do not fit, storage holds 4");
    CHECK_ERROR(storage_fill_value(s, NULL, 0, 1), -1,
        "storage_fill_value: value must be non-null");
    storage_release(s);
}
