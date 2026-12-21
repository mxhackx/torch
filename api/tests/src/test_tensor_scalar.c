/*
** EPITECH PROJECT, 2026
** tensor_backend
** File description:
** tensor_scalar unit tests
*/
#include "main.h"
#include <criterion/criterion.h>
#include <string.h>

static const uint64_t shape3[1] = {3};

static tensor_t *ints(void)
{
    const int32_t v[3] = {1, 2, 3};

    return tensor_from_data(v, sizeof(v), 1, shape3, 1, DT_INT32);
}

static void expect_i32(tensor_t *t, const int32_t *data)
{
    cr_assert_not_null(t, "%s", last_error());
    cr_assert_eq(t->dtype, DT_INT32);
    cr_assert_eq(tensor_numel(t), 3);
    cr_assert_arr_eq(tensor_const_data(t), data, 3 * sizeof(*data));
    tensor_release(t);
}

static int64_t digits_i(int64_t x, int64_t y)
{
    return x * 10 + y;
}

static double digits_f(double x, double y)
{
    return x * 10 + y;
}

Test(tensor_scalar, operand_order_with_rop)
{
    tensor_t *t = ints();
    const int32_t two = 2;
    const int32_t six = 6;
    const int32_t tensor_first[3] = {-1, 0, 1};
    const int32_t scalar_first[3] = {1, 0, -1};
    const int32_t quotient[3] = {6, 3, 2};

    expect_i32(tensor_scalar("test", t, &two, DT_INT32, OP_SUB, NULL, false), tensor_first);
    expect_i32(tensor_scalar("test", t, &two, DT_INT32, OP_SUB, NULL, true), scalar_first);
    expect_i32(tensor_scalar("test", t, &six, DT_INT32, OP_DIV, NULL, true), quotient);
    tensor_release(t);
}

Test(tensor_scalar, float_scalar_keeps_its_fraction)
{
    tensor_t *t = ints();
    const double factor = 2.5;
    tensor_t *out = tensor_scalar("test", t, &factor, DT_FLOAT64, OP_MUL, NULL, false);
    const double *p;

    cr_assert_not_null(out, "%s", last_error());
    cr_assert_eq(out->dtype, DT_FLOAT64);
    p = tensor_const_data(out);
    cr_assert_float_eq(p[0], 2.5, 1e-12);
    cr_assert_float_eq(p[1], 5.0, 1e-12);
    cr_assert_float_eq(p[2], 7.5, 1e-12);
    tensor_release(out);
    tensor_release(t);
}

Test(tensor_scalar, custom_functions_and_order)
{
    tensor_t *t = ints();
    const int32_t three = 3;
    const binary_fns_t fns = {digits_i, digits_f};
    const int32_t tensor_first[3] = {13, 23, 33};
    const int32_t scalar_first[3] = {31, 32, 33};

    expect_i32(tensor_scalar("test", t, &three, DT_INT32, OP_CUSTOM_BINARY, &fns, false), tensor_first);
    expect_i32(tensor_scalar("test", t, &three, DT_INT32, OP_CUSTOM_BINARY, &fns, true), scalar_first);
    tensor_release(t);
}

Test(tensor_scalar, integer_division_by_zero)
{
    const int32_t v[3] = {1, 0, 3};
    const int32_t zero = 0;
    const int32_t one = 1;
    const double fzero = 0.0;
    tensor_t *t = tensor_from_data(v, sizeof(v), 1, shape3, 1, DT_INT32);
    tensor_t *out;

    cr_assert_null(tensor_scalar("test", t, &zero, DT_INT32, OP_DIV, NULL, false));
    cr_assert_str_eq(last_error(), "test: integer division by zero");
    cr_assert_null(tensor_scalar("test", t, &one, DT_INT32, OP_MOD, NULL, true));
    cr_assert_str_eq(last_error(), "test: integer division by zero");
    out = tensor_scalar("test", t, &fzero, DT_FLOAT64, OP_DIV, NULL, false);
    cr_assert_not_null(out, "%s", last_error());
    cr_assert(((const double *)tensor_const_data(out))[0] > 1e300);
    tensor_release(out);
    tensor_release(t);
}

Test(tensor_scalar, transposed_view_and_empty_tensor)
{
    const uint64_t s23[2] = {2, 3};
    const uint64_t s0[1] = {0};
    const int32_t v[6] = {1, 2, 3, 4, 5, 6};
    const int32_t ten = 10;
    tensor_t *a = tensor_from_data(v, sizeof(v), 2, s23, 2, DT_INT32);
    tensor_t *t = tensor_transpose(a, 0, 1);
    tensor_t *out = tensor_scalar("test", t, &ten, DT_INT32, OP_ADD, NULL, false);
    const int32_t want[6] = {11, 14, 12, 15, 13, 16};
    tensor_t *empty = tensor_empty(1, s0, 1, DT_INT32);

    cr_assert_not_null(out, "%s", last_error());
    cr_assert_arr_eq(tensor_const_data(out), want, sizeof(want));
    tensor_release(out);
    out = tensor_scalar("test", empty, &ten, DT_INT32, OP_ADD, NULL, false);
    cr_assert_not_null(out, "%s", last_error());
    cr_assert_eq(tensor_numel(out), 0);
    tensor_release(out);
    tensor_release(empty);
    tensor_release(t);
    tensor_release(a);
}

Test(tensor_scalar, errors_name_the_caller)
{
    tensor_t *t = ints();
    const int32_t one = 1;
    const binary_fns_t fns = {digits_i, NULL};

    cr_assert_null(tensor_scalar("test", NULL, &one, DT_INT32, OP_ADD, NULL, false));
    cr_assert_str_eq(last_error(), "test: tensor is NULL");
    cr_assert_null(tensor_scalar("test", t, NULL, DT_INT32, OP_ADD, NULL, false));
    cr_assert_str_eq(last_error(), "test: value is NULL");
    cr_assert_null(tensor_scalar("test", t, &one, (dtype_t)99, OP_ADD, NULL, false));
    cr_assert_not_null(strstr(last_error(), "test: 99 dtype is invalid"));
    cr_assert_null(tensor_scalar("test", t, &one, DT_INT32, OP_CUSTOM_BINARY, NULL, false));
    cr_assert_not_null(strstr(last_error(), "test: invalid operation"));
    cr_assert_null(tensor_scalar("test", t, &one, DT_INT32, OP_CUSTOM_BINARY, &fns, false));
    cr_assert_str_eq(last_error(), "test: fns->i and fns->f must not be NULL");
    tensor_release(t);
}
