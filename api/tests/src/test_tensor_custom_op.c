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
    cr_assert_not_null(strstr(last_error(), "tensor_custom_binary_op: invalid operation "));
    cr_assert_not_null(strstr(last_error(),
        "(custom functions are required for, and only for, a custom operation)"));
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
    cr_assert_str_eq(last_error(), "tensor_custom_unary_op: tensor is NULL");
    cr_assert_null(tensor_unary("test", x, UOP_NEG, &ok));
    cr_assert_null(tensor_unary("test", x, OP_COUNT, NULL));
    tensor_release(x);
}

Test(tensor_custom_binary_op, invalid_operation_is_rejected)
{
    const binary_fns_t ok = {max_i, max_f};
    const int32_t a[2] = {1, 2};
    tensor_t *x = make(DT_INT32, a, sizeof(a), 2);

    cr_assert_null(tensor_elementwise("test", x, x, (tensor_op_t)-1, NULL));
    cr_assert_null(tensor_elementwise("test", x, x, OP_COUNT, &ok));
    cr_assert_null(tensor_elementwise("test", x, x, OP_CUSTOM_BINARY, NULL));
    tensor_release(x);
}

Test(tensor_custom_binary_op, shape_mismatch_and_non_contiguous_operands)
{
    const binary_fns_t fns = {max_i, max_f};
    const int32_t a[6] = {1, 2, 3, 4, 5, 6};
    const uint64_t shape[2] = {2, 3};
    const uint64_t swapped[2] = {3, 2};
    const uint64_t strides[2] = {1, 3};
    tensor_t *x = tensor_from_data(a, sizeof(a), 2, shape, 2, DT_INT32);
    tensor_t *t = tensor_view(x, 2, swapped, 2, strides, 0);
    tensor_t *r = NULL;
    const int32_t expected[6] = {1, 4, 2, 5, 3, 6};

    cr_assert_not_null(t, "%s", last_error());
    cr_assert_null(tensor_custom_binary_op(x, t, &fns));
    cr_assert_str_eq(last_error(), "tensor_custom_binary_op: shape mismatch "
        "(ndim 2 and 2, or different sizes)");
    r = tensor_custom_binary_op(t, t, &fns);
    cr_assert_not_null(r, "%s", last_error());
    for (int i = 0; i < 6; i++)
        cr_assert_eq(((const int32_t *)storage_data(r->storage))[i], expected[i], "element %d", i);
    tensor_release(r);
    tensor_release(t);
    tensor_release(x);
}

Test(tensor_custom_unary_op, empty_and_scalar_tensors)
{
    const unary_fns_t fns = {square_i, square_f};
    const double v = 3.0;
    const uint64_t empty[1] = {0};
    tensor_t *s = tensor_full(0, NULL, 0, DT_FLOAT64, &v);
    tensor_t *e = tensor_new(1, empty, 1, DT_INT64);
    tensor_t *rs = tensor_custom_unary_op(s, &fns);
    tensor_t *re = tensor_custom_unary_op(e, &fns);
    double out = 0;

    cr_assert_not_null(rs, "%s", last_error());
    cr_assert(tensor_get(rs, NULL, 0, &out));
    cr_assert_eq(out, 9.0);
    cr_assert_not_null(re, "%s", last_error());
    cr_assert_eq(tensor_numel(re), 0);
    tensor_release(re);
    tensor_release(rs);
    tensor_release(e);
    tensor_release(s);
}
