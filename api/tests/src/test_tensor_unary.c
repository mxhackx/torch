/*
** EPITECH PROJECT, 2026
** tensor_backend
** File description:
** tensor_neg, tensor_abs, tensor_log, tensor_exp and tensor_sqrt unit tests
*/
#include "main.h"
#include <criterion/criterion.h>
#include <math.h>

static tensor_t *make(dtype_t dtype, const void *data, size_t nbytes,
    uint64_t n)
{
    const uint64_t shape[1] = {n};
    tensor_t *t = tensor_from_data(data, nbytes, 1, shape, 1, dtype);

    cr_assert_not_null(t, "%s", last_error());
    return t;
}

Test(tensor_unary, neg_and_abs_keep_the_dtype)
{
    const int32_t a[4] = {1, -2, 0, 7};
    tensor_t *x = make(DT_INT32, a, sizeof(a), 4);
    tensor_t *n = tensor_neg(x);
    tensor_t *b = tensor_abs(x);
    const int32_t *nd = NULL;
    const int32_t *bd = NULL;

    cr_assert_not_null(n, "%s", last_error());
    cr_assert_not_null(b, "%s", last_error());
    cr_assert_eq(n->dtype, DT_INT32);
    cr_assert_eq(b->dtype, DT_INT32);
    nd = storage_data(n->storage);
    bd = storage_data(b->storage);
    for (int i = 0; i < 4; i++){
        cr_assert_eq(nd[i], -a[i]);
        cr_assert_eq(bd[i], abs(a[i]));
    }
    tensor_release(b);
    tensor_release(n);
    tensor_release(x);
}

Test(tensor_unary, abs_and_neg_on_int64_min_do_not_crash)
{
    const int64_t a[2] = {INT64_MIN, 5};
    tensor_t *x = make(DT_INT64, a, sizeof(a), 2);
    tensor_t *n = tensor_neg(x);
    tensor_t *b = tensor_abs(x);

    cr_assert_not_null(n, "%s", last_error());
    cr_assert_not_null(b, "%s", last_error());
    cr_assert_eq(((const int64_t *)storage_data(n->storage))[0], INT64_MIN);
    cr_assert_eq(((const int64_t *)storage_data(b->storage))[0], INT64_MIN);
    tensor_release(b);
    tensor_release(n);
    tensor_release(x);
}

Test(tensor_unary, float_neg_and_abs)
{
    const double a[3] = {1.5, -2.5, 0.0};
    tensor_t *x = make(DT_FLOAT64, a, sizeof(a), 3);
    tensor_t *n = tensor_neg(x);
    tensor_t *b = tensor_abs(x);

    cr_assert_not_null(n, "%s", last_error());
    cr_assert_not_null(b, "%s", last_error());
    for (int i = 0; i < 3; i++){
        cr_assert_eq(((const double *)storage_data(n->storage))[i], -a[i]);
        cr_assert_eq(((const double *)storage_data(b->storage))[i], fabs(a[i]));
    }
    tensor_release(b);
    tensor_release(n);
    tensor_release(x);
}

Test(tensor_unary, log_exp_sqrt_of_an_integer_give_a_float32)
{
    const int32_t a[3] = {1, 4, 9};
    tensor_t *x = make(DT_INT32, a, sizeof(a), 3);
    tensor_t *l = tensor_log(x);
    tensor_t *e = tensor_exp(x);
    tensor_t *s = tensor_sqrt(x);

    cr_assert_not_null(l, "%s", last_error());
    cr_assert_not_null(e, "%s", last_error());
    cr_assert_not_null(s, "%s", last_error());
    cr_assert_eq(l->dtype, DT_FLOAT32);
    cr_assert_eq(e->dtype, DT_FLOAT32);
    cr_assert_eq(s->dtype, DT_FLOAT32);
    for (int i = 0; i < 3; i++){
        cr_assert_float_eq(((const float *)storage_data(l->storage))[i], logf((float)a[i]), 1e-6);
        cr_assert_float_eq(((const float *)storage_data(e->storage))[i], expf((float)a[i]), 1e-3);
        cr_assert_float_eq(((const float *)storage_data(s->storage))[i], sqrtf((float)a[i]), 1e-6);
    }
    tensor_release(s);
    tensor_release(e);
    tensor_release(l);
    tensor_release(x);
}

Test(tensor_unary, float64_is_kept)
{
    const double a[2] = {2.0, 1.0};
    tensor_t *x = make(DT_FLOAT64, a, sizeof(a), 2);
    tensor_t *l = tensor_log(x);

    cr_assert_not_null(l, "%s", last_error());
    cr_assert_eq(l->dtype, DT_FLOAT64);
    cr_assert_float_eq(((const double *)storage_data(l->storage))[0], log(2.0), 1e-15);
    tensor_release(l);
    tensor_release(x);
}

Test(tensor_unary, log_and_sqrt_edge_values_follow_pytorch)
{
    const double a[3] = {0.0, -1.0, -4.0};
    tensor_t *x = make(DT_FLOAT64, a, sizeof(a), 3);
    tensor_t *l = tensor_log(x);
    tensor_t *s = tensor_sqrt(x);
    const double *ld = NULL;
    const double *sd = NULL;

    cr_assert_not_null(l, "%s", last_error());
    cr_assert_not_null(s, "%s", last_error());
    ld = storage_data(l->storage);
    sd = storage_data(s->storage);
    cr_assert(isinf(ld[0]) && ld[0] < 0);
    cr_assert(isnan(ld[1]));
    cr_assert_eq(sd[0], 0.0);
    cr_assert(isnan(sd[1]));
    cr_assert(isnan(sd[2]));
    tensor_release(s);
    tensor_release(l);
    tensor_release(x);
}

Test(tensor_unary, non_contiguous_input)
{
    const double a[6] = {1, 2, 3, 4, 5, 6};
    const uint64_t shape[2] = {2, 3};
    const uint64_t strides[2] = {1, 3};
    tensor_t *base = tensor_from_data(a, sizeof(a), 2, shape, 2, DT_FLOAT64);
    tensor_t *view = tensor_view(base, 2, (uint64_t[2]){3, 2}, 2, strides, 0);
    tensor_t *r = NULL;
    const double expected[6] = {-1, -4, -2, -5, -3, -6};

    cr_assert_not_null(view, "%s", last_error());
    r = tensor_neg(view);
    cr_assert_not_null(r, "%s", last_error());
    cr_assert(tensor_is_contiguous(r));
    for (int i = 0; i < 6; i++)
        cr_assert_eq(((const double *)storage_data(r->storage))[i], expected[i], "element %d", i);
    tensor_release(r);
    tensor_release(view);
    tensor_release(base);
}

Test(tensor_unary, scalar_and_empty)
{
    const double v = 4.0;
    const uint64_t empty[1] = {0};
    tensor_t *x = tensor_full(0, NULL, 0, DT_FLOAT64, &v);
    tensor_t *r = tensor_sqrt(x);
    tensor_t *e = tensor_new(1, empty, 1, DT_INT32);
    tensor_t *re = tensor_exp(e);
    double out = 0;

    cr_assert(tensor_get(r, NULL, 0, &out));
    cr_assert_eq(out, 2.0);
    cr_assert_not_null(re, "%s", last_error());
    cr_assert_eq(re->dtype, DT_FLOAT32);
    cr_assert_eq(tensor_numel(re), 0);
    tensor_release(re);
    tensor_release(e);
    tensor_release(r);
    tensor_release(x);
}

Test(tensor_unary, errors_name_the_calling_function)
{
    cr_assert_null(tensor_log(NULL));
    cr_assert_str_eq(last_error(), "tensor_log: tensor is not valid");
    cr_assert_null(tensor_neg(NULL));
    cr_assert_str_eq(last_error(), "tensor_neg: tensor is not valid");
    cr_assert_null(tensor_abs(NULL));
    cr_assert_str_eq(last_error(), "tensor_abs: tensor is not valid");
    cr_assert_null(tensor_exp(NULL));
    cr_assert_str_eq(last_error(), "tensor_exp: tensor is not valid");
    cr_assert_null(tensor_sqrt(NULL));
    cr_assert_str_eq(last_error(), "tensor_sqrt: tensor is not valid");
}

Test(tensor_unary, operand_is_not_modified_and_result_is_independent)
{
    const double a[2] = {4.0, 9.0};
    tensor_t *x = make(DT_FLOAT64, a, sizeof(a), 2);
    tensor_t *r = tensor_sqrt(x);

    cr_assert_not_null(r, "%s", last_error());
    cr_assert_neq(r->storage, x->storage);
    cr_assert_eq(((const double *)storage_data(x->storage))[0], 4.0);
    cr_assert_eq(((const double *)storage_data(x->storage))[1], 9.0);
    tensor_release(r);
    tensor_release(x);
}

Test(tensor_unary, bool_and_uint8_inputs)
{
    const uint8_t a[2] = {0, 1};
    const uint8_t u[2] = {0, 200};
    tensor_t *b = make(DT_BOOL, a, sizeof(a), 2);
    tensor_t *x = make(DT_UINT8, u, sizeof(u), 2);
    tensor_t *nb = tensor_neg(b);
    tensor_t *nx = tensor_neg(x);
    tensor_t *eb = tensor_exp(b);

    cr_assert_not_null(nb, "%s", last_error());
    cr_assert_not_null(nx, "%s", last_error());
    cr_assert_not_null(eb, "%s", last_error());
    cr_assert_eq(nb->dtype, DT_BOOL);
    cr_assert_eq(((const uint8_t *)storage_data(nb->storage))[1], 1, "neg on a bool is the identity");
    cr_assert_eq(((const uint8_t *)storage_data(nx->storage))[1], 56, "neg on uint8 wraps");
    cr_assert_eq(eb->dtype, DT_FLOAT32);
    cr_assert_float_eq(((const float *)storage_data(eb->storage))[1], expf(1.0f), 1e-5);
    tensor_release(eb);
    tensor_release(nx);
    tensor_release(nb);
    tensor_release(x);
    tensor_release(b);
}

Test(tensor_unary, works_on_the_maximum_number_of_dimensions)
{
    const uint64_t shape[MAX_NDIM] = {2, 2, 2, 2, 2, 2, 2, 2};
    const int32_t v = -3;
    tensor_t *x = tensor_full(MAX_NDIM, shape, MAX_NDIM, DT_INT32, &v);
    tensor_t *r = tensor_abs(x);

    cr_assert_not_null(r, "%s", last_error());
    cr_assert_eq(tensor_numel(r), 256);
    for (int i = 0; i < 256; i++)
        cr_assert_eq(((const int32_t *)storage_data(r->storage))[i], 3);
    tensor_release(r);
    tensor_release(x);
}

Test(tensor_unary, invalid_operation_is_rejected)
{
    const double a[2] = {1.0, 2.0};
    tensor_t *x = make(DT_FLOAT64, a, sizeof(a), 2);

    cr_assert_null(tensor_unary("test", x, (tensor_unary_op_t)-1, NULL));
    cr_assert_str_eq(last_error(), "test: invalid operation -1 (custom "
        "functions are required for, and only for, a custom operation)");
    cr_assert_null(tensor_unary("test", x, UOP_CUSTOM_UNARY, NULL));
    tensor_release(x);
}
