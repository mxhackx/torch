/*
** EPITECH PROJECT, 2026
** tensor_backend
** File description:
** tensor_custom_binary_op and tensor_custom_unary_op unit tests
*/
#include "main.h"
#include <criterion/criterion.h>

static int64_t max_i(int64_t x, int64_t y){return x > y ? x : y;}
static double max_f(double x, double y){return x > y ? x : y;}
static int64_t square_i(int64_t x){return x * x;}
static double square_f(double x){return x * x;}

static tensor_t *make(dtype_t dtype, const void *data, size_t nbytes,
    uint64_t n)
{
    const uint64_t shape[1] = {n};
    tensor_t *t = tensor_from_data(data, nbytes, 1, shape, 1, dtype);

    cr_assert_not_null(t, "%s", last_error());
    return t;
}

Test(tensor_custom_binary_op, uses_the_integer_function_for_integers)
{
    const binary_fns_t fns = {max_i, max_f};
    const int32_t a[3] = {1, 9, 3};
    const int32_t b[3] = {4, 2, 3};
    const int32_t expected[3] = {4, 9, 3};
    tensor_t *x = make(DT_INT32, a, sizeof(a), 3);
    tensor_t *y = make(DT_INT32, b, sizeof(b), 3);
    tensor_t *r = tensor_custom_binary_op(x, y, &fns);

    cr_assert_not_null(r, "%s", last_error());
    cr_assert_eq(r->dtype, DT_INT32);
    for (int i = 0; i < 3; i++)
        cr_assert_eq(((const int32_t *)storage_data(r->storage))[i], expected[i]);
    tensor_release(r);
    tensor_release(y);
    tensor_release(x);
}

Test(tensor_custom_binary_op, uses_the_float_function_for_floats)
{
    const binary_fns_t fns = {max_i, max_f};
    const int32_t a[2] = {1, 9};
    const float b[2] = {4.5f, 2.5f};
    tensor_t *x = make(DT_INT32, a, sizeof(a), 2);
    tensor_t *y = make(DT_FLOAT32, b, sizeof(b), 2);
    tensor_t *r = tensor_custom_binary_op(x, y, &fns);

    cr_assert_not_null(r, "%s", last_error());
    cr_assert_eq(r->dtype, DT_FLOAT32);
    cr_assert_eq(((const float *)storage_data(r->storage))[0], 4.5f);
    cr_assert_eq(((const float *)storage_data(r->storage))[1], 9.0f);
    tensor_release(r);
    tensor_release(y);
    tensor_release(x);
}

Test(tensor_custom_binary_op, errors)
{
    const binary_fns_t no_int = {NULL, max_f};
    const binary_fns_t no_float = {max_i, NULL};
    const binary_fns_t ok = {max_i, max_f};
    const int32_t a[2] = {1, 2};
    tensor_t *x = make(DT_INT32, a, sizeof(a), 2);

    cr_assert_null(tensor_custom_binary_op(x, x, NULL));
    cr_assert_str_eq(last_error(), "tensor_custom_binary_op: invalid operation "
        "6 (custom functions are required for, and only for, a custom operation)");
    cr_assert_null(tensor_custom_binary_op(x, x, &no_int));
    cr_assert_str_eq(last_error(),
        "tensor_custom_binary_op: fns->i and fns->f must not be NULL");
    cr_assert_null(tensor_custom_binary_op(x, x, &no_float));
    cr_assert_null(tensor_custom_binary_op(NULL, x, &ok));
    cr_assert_str_eq(last_error(), "tensor_custom_binary_op: a or b is not valid");
    cr_assert_null(tensor_elementwise("test", x, x, OP_ADD, &ok));
    cr_assert_null(tensor_elementwise("test", x, x, OP_COUNT, NULL));
    tensor_release(x);
}

Test(tensor_custom_unary_op, keeps_the_dtype)
{
    const unary_fns_t fns = {square_i, square_f};
    const int32_t a[3] = {-2, 3, 4};
    const double b[2] = {1.5, -2.0};
    tensor_t *x = make(DT_INT32, a, sizeof(a), 3);
    tensor_t *y = make(DT_FLOAT64, b, sizeof(b), 2);
    tensor_t *r = tensor_custom_unary_op(x, &fns);
    tensor_t *s = tensor_custom_unary_op(y, &fns);

    cr_assert_not_null(r, "%s", last_error());
    cr_assert_not_null(s, "%s", last_error());
    cr_assert_eq(r->dtype, DT_INT32);
    cr_assert_eq(s->dtype, DT_FLOAT64);
    cr_assert_eq(((const int32_t *)storage_data(r->storage))[0], 4);
    cr_assert_eq(((const int32_t *)storage_data(r->storage))[2], 16);
    cr_assert_eq(((const double *)storage_data(s->storage))[0], 2.25);
    cr_assert_eq(((const double *)storage_data(s->storage))[1], 4.0);
    tensor_release(s);
    tensor_release(r);
    tensor_release(y);
    tensor_release(x);
}

Test(tensor_custom_unary_op, errors)
{
    const unary_fns_t no_int = {NULL, square_f};
    const unary_fns_t ok = {square_i, square_f};
    const int32_t a[2] = {1, 2};
    tensor_t *x = make(DT_INT32, a, sizeof(a), 2);

    cr_assert_null(tensor_custom_unary_op(x, NULL));
    cr_assert_null(tensor_custom_unary_op(x, &no_int));
    cr_assert_str_eq(last_error(),
        "tensor_custom_unary_op: fns->i and fns->f must not be NULL");
    cr_assert_null(tensor_custom_unary_op(NULL, &ok));
    cr_assert_str_eq(last_error(), "tensor_custom_unary_op: tensor is not valid");
    cr_assert_null(tensor_unary("test", x, UOP_NEG, &ok));
    cr_assert_null(tensor_unary("test", x, UOP_COUNT, NULL));
    tensor_release(x);
}
