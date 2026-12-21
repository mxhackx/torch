/*
** EPITECH PROJECT, 2026
** tensor_backend
** File description:
** tensor_broadcast_elementwise unit tests
*/
#include "main.h"
#include <criterion/criterion.h>
#include <string.h>

static tensor_t *from_i32(const int32_t *v, size_t n, uint8_t ndim,
    const uint64_t *shape)
{
    return tensor_from_data(v, n * sizeof(*v), ndim, shape, ndim, DT_INT32);
}

static void expect_i32(tensor_t *t, uint8_t ndim, const uint64_t *shape,
    const int32_t *data)
{
    size_t n = 1;

    cr_assert_not_null(t, "%s", last_error());
    cr_assert_eq(t->dtype, DT_INT32);
    cr_assert_eq(t->ndim, ndim);
    for (uint8_t i = 0; i < ndim; i++){
        cr_assert_eq(t->shape[i], shape[i]);
        n *= shape[i];
    }
    cr_assert_arr_eq(tensor_const_data(t), data, n * sizeof(*data));
    tensor_release(t);
}

Test(tensor_broadcast_elementwise, four_dims_with_two_dims)
{
    const uint64_t s4[4] = {2, 2, 2, 2};
    const uint64_t s2[2] = {2, 2};
    const int32_t d[16] = {2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2};
    const int32_t w[4] = {1, 2, 3, 4};
    const int32_t want[16] = {2, 4, 6, 8, 2, 4, 6, 8, 2, 4, 6, 8, 2, 4, 6, 8};
    tensor_t *a = from_i32(d, 16, 4, s4);
    tensor_t *b = from_i32(w, 4, 2, s2);

    expect_i32(tensor_broadcast_elementwise("test", a, b, OP_MUL, NULL), 4, s4, want);
    tensor_release(a);
    tensor_release(b);
}

Test(tensor_broadcast_elementwise, matrix_with_vector_and_with_column)
{
    const uint64_t s23[2] = {2, 3};
    const uint64_t s3[1] = {3};
    const uint64_t s21[2] = {2, 1};
    const int32_t d[6] = {1, 2, 3, 4, 5, 6};
    const int32_t row[3] = {10, 20, 30};
    const int32_t col[2] = {100, 200};
    const int32_t by_row[6] = {11, 22, 33, 14, 25, 36};
    const int32_t by_col[6] = {101, 102, 103, 204, 205, 206};
    tensor_t *a = from_i32(d, 6, 2, s23);
    tensor_t *r = from_i32(row, 3, 1, s3);
    tensor_t *c = from_i32(col, 2, 2, s21);

    expect_i32(tensor_broadcast_elementwise("test", a, r, OP_ADD, NULL), 2, s23, by_row);
    expect_i32(tensor_broadcast_elementwise("test", a, c, OP_ADD, NULL), 2, s23, by_col);
    tensor_release(a);
    tensor_release(r);
    tensor_release(c);
}

Test(tensor_broadcast_elementwise, both_sides_grow_and_operand_order)
{
    const uint64_t s21[2] = {2, 1};
    const uint64_t s13[2] = {1, 3};
    const uint64_t s23[2] = {2, 3};
    const int32_t col[2] = {10, 20};
    const int32_t row[3] = {1, 2, 3};
    const int32_t sub[6] = {9, 8, 7, 19, 18, 17};
    const int32_t rsub[6] = {-9, -8, -7, -19, -18, -17};
    tensor_t *c = from_i32(col, 2, 2, s21);
    tensor_t *r = from_i32(row, 3, 2, s13);

    expect_i32(tensor_broadcast_elementwise("test", c, r, OP_SUB, NULL), 2, s23, sub);
    expect_i32(tensor_broadcast_elementwise("test", r, c, OP_SUB, NULL), 2, s23, rsub);
    tensor_release(c);
    tensor_release(r);
}

Test(tensor_broadcast_elementwise, promotes_dtype_and_reads_views)
{
    const uint64_t s23[2] = {2, 3};
    const uint64_t s2[1] = {2};
    const int32_t d[6] = {1, 2, 3, 4, 5, 6};
    const double w[2] = {0.5, 2.0};
    tensor_t *a = from_i32(d, 6, 2, s23);
    tensor_t *t = tensor_transpose(a, 0, 1);
    tensor_t *b = tensor_from_data(w, sizeof(w), 1, s2, 1, DT_FLOAT64);
    tensor_t *out = tensor_broadcast_elementwise("test", t, b, OP_MUL, NULL);
    const double *p;

    cr_assert_not_null(out, "%s", last_error());
    cr_assert_eq(out->dtype, DT_FLOAT64);
    cr_assert_eq(out->shape[0], 3);
    cr_assert_eq(out->shape[1], 2);
    p = tensor_const_data(out);
    cr_assert_float_eq(p[0], 0.5, 1e-12);
    cr_assert_float_eq(p[1], 8.0, 1e-12);
    cr_assert_float_eq(p[4], 1.5, 1e-12);
    cr_assert_float_eq(p[5], 12.0, 1e-12);
    tensor_release(out);
    tensor_release(b);
    tensor_release(t);
    tensor_release(a);
}

Test(tensor_broadcast_elementwise, empty_operand)
{
    const uint64_t s03[2] = {0, 3};
    const uint64_t s3[1] = {3};
    const int32_t w[3] = {1, 2, 3};
    tensor_t *a = tensor_empty(2, s03, 2, DT_INT32);
    tensor_t *b = from_i32(w, 3, 1, s3);
    tensor_t *out = tensor_broadcast_elementwise("test", a, b, OP_ADD, NULL);

    cr_assert_not_null(out, "%s", last_error());
    cr_assert_eq(tensor_numel(out), 0);
    cr_assert_eq(out->shape[0], 0);
    tensor_release(out);
    tensor_release(a);
    tensor_release(b);
}

Test(tensor_broadcast_elementwise, errors_name_the_caller)
{
    const uint64_t s23[2] = {2, 3};
    const uint64_t s4[1] = {4};
    const int32_t d[6] = {1, 2, 3, 4, 5, 6};
    const int32_t w[4] = {1, 2, 3, 4};
    tensor_t *a = from_i32(d, 6, 2, s23);
    tensor_t *b = from_i32(w, 4, 1, s4);

    cr_assert_null(tensor_broadcast_elementwise("test", a, b, OP_ADD, NULL));
    cr_assert_not_null(strstr(last_error(), "incompatible"));
    cr_assert_null(tensor_broadcast_elementwise("test", NULL, b, OP_ADD, NULL));
    cr_assert_str_eq(last_error(), "test: tensor is NULL");
    tensor_release(b);
    b = from_i32(w, 3, 1, (const uint64_t[]){3});
    cr_assert_null(tensor_broadcast_elementwise("test", a, b, OP_CUSTOM_BINARY, NULL));
    cr_assert_not_null(strstr(last_error(), "test: invalid operation"));
    tensor_release(a);
    tensor_release(b);
}
