/*
** EPITECH PROJECT, 2026
** tensor_backend
** File description:
** tensor_sub, tensor_mul, tensor_div, tensor_mod and tensor_pow unit tests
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

static tensor_t *run_i32(tensor_t *(*op)(const tensor_t *, const tensor_t *),
    const int32_t *a, const int32_t *b, uint64_t n)
{
    tensor_t *x = make(DT_INT32, a, n * sizeof(*a), n);
    tensor_t *y = make(DT_INT32, b, n * sizeof(*b), n);
    tensor_t *r = op(x, y);

    tensor_release(y);
    tensor_release(x);
    return r;
}

Test(tensor_binary_ops, sub_mul_int32)
{
    const int32_t a[3] = {10, 20, 30};
    const int32_t b[3] = {1, 2, 3};
    tensor_t *s = run_i32(tensor_sub, a, b, 3);
    tensor_t *m = run_i32(tensor_mul, a, b, 3);
    const int32_t *sd = NULL;
    const int32_t *md = NULL;

    cr_assert_not_null(s, "%s", last_error());
    cr_assert_not_null(m, "%s", last_error());
    sd = storage_data(s->storage);
    md = storage_data(m->storage);
    for (int i = 0; i < 3; i++){
        cr_assert_eq(sd[i], a[i] - b[i]);
        cr_assert_eq(md[i], a[i] * b[i]);
    }
    tensor_release(m);
    tensor_release(s);
}

Test(tensor_binary_ops, div_and_mod_int32_truncate_toward_zero)
{
    const int32_t a[4] = {7, -7, 7, -7};
    const int32_t b[4] = {2, 2, -2, -2};
    tensor_t *d = run_i32(tensor_div, a, b, 4);
    tensor_t *m = run_i32(tensor_mod, a, b, 4);
    const int32_t *dd = NULL;
    const int32_t *md = NULL;

    cr_assert_not_null(d, "%s", last_error());
    cr_assert_not_null(m, "%s", last_error());
    dd = storage_data(d->storage);
    md = storage_data(m->storage);
    for (int i = 0; i < 4; i++){
        cr_assert_eq(dd[i], a[i] / b[i]);
        cr_assert_eq(md[i], a[i] % b[i]);
    }
    tensor_release(m);
    tensor_release(d);
}

Test(tensor_binary_ops, integer_division_by_zero_is_an_error)
{
    const int32_t a[2] = {1, 2};
    const int32_t b[2] = {1, 0};

    cr_assert_null(run_i32(tensor_div, a, b, 2));
    cr_assert_str_eq(last_error(), "tensor_div: integer division by zero");
    cr_assert_null(run_i32(tensor_mod, a, b, 2));
    cr_assert_str_eq(last_error(), "tensor_mod: integer division by zero");
}

Test(tensor_binary_ops, int64_min_divided_by_minus_one_does_not_crash)
{
    const int64_t a[2] = {INT64_MIN, 6};
    const int64_t b[2] = {-1, -1};
    tensor_t *x = make(DT_INT64, a, sizeof(a), 2);
    tensor_t *y = make(DT_INT64, b, sizeof(b), 2);
    tensor_t *d = tensor_div(x, y);
    tensor_t *m = tensor_mod(x, y);

    cr_assert_not_null(d, "%s", last_error());
    cr_assert_not_null(m, "%s", last_error());
    cr_assert_eq(((const int64_t *)storage_data(d->storage))[0], INT64_MIN);
    cr_assert_eq(((const int64_t *)storage_data(m->storage))[0], 0);
    tensor_release(m);
    tensor_release(d);
    tensor_release(y);
    tensor_release(x);
}

Test(tensor_binary_ops, float_division_by_zero_gives_inf_and_nan)
{
    const double a[3] = {1.0, -1.0, 0.0};
    const double b[3] = {0.0, 0.0, 0.0};
    tensor_t *x = make(DT_FLOAT64, a, sizeof(a), 3);
    tensor_t *y = make(DT_FLOAT64, b, sizeof(b), 3);
    tensor_t *r = tensor_div(x, y);
    const double *data = NULL;

    cr_assert_not_null(r, "%s", last_error());
    data = storage_data(r->storage);
    cr_assert(isinf(data[0]) && data[0] > 0);
    cr_assert(isinf(data[1]) && data[1] < 0);
    cr_assert(isnan(data[2]));
    tensor_release(r);
    tensor_release(y);
    tensor_release(x);
}

Test(tensor_binary_ops, int_divided_by_float_is_a_float_division)
{
    const int32_t a[2] = {1, 3};
    const float b[2] = {2.0f, 0.0f};
    tensor_t *x = make(DT_INT32, a, sizeof(a), 2);
    tensor_t *y = make(DT_FLOAT32, b, sizeof(b), 2);
    tensor_t *r = tensor_div(x, y);
    const float *data = NULL;

    cr_assert_not_null(r, "%s", last_error());
    cr_assert_eq(r->dtype, DT_FLOAT32);
    data = storage_data(r->storage);
    cr_assert_float_eq(data[0], 0.5f, 1e-6);
    cr_assert(isinf(data[1]));
    tensor_release(r);
    tensor_release(y);
    tensor_release(x);
}

Test(tensor_binary_ops, float_mod_uses_fmod)
{
    const double a[2] = {5.5, -5.5};
    const double b[2] = {2.0, 2.0};
    tensor_t *x = make(DT_FLOAT64, a, sizeof(a), 2);
    tensor_t *y = make(DT_FLOAT64, b, sizeof(b), 2);
    tensor_t *r = tensor_mod(x, y);
    const double *data = NULL;

    cr_assert_not_null(r, "%s", last_error());
    data = storage_data(r->storage);
    cr_assert_float_eq(data[0], 1.5, 1e-12);
    cr_assert_float_eq(data[1], -1.5, 1e-12);
    tensor_release(r);
    tensor_release(y);
    tensor_release(x);
}

Test(tensor_binary_ops, pow_int_and_float)
{
    const int32_t a[5] = {2, 3, 0, -2, 5};
    const int32_t b[5] = {10, 0, 0, 3, -1};
    const int32_t expected[5] = {1024, 1, 1, -8, 0};
    tensor_t *r = run_i32(tensor_pow, a, b, 5);
    const int32_t *data = NULL;
    const double fa[2] = {2.0, 9.0};
    const double fb[2] = {0.5, 0.5};
    tensor_t *x = make(DT_FLOAT64, fa, sizeof(fa), 2);
    tensor_t *y = make(DT_FLOAT64, fb, sizeof(fb), 2);
    tensor_t *f = tensor_pow(x, y);

    cr_assert_not_null(r, "%s", last_error());
    data = storage_data(r->storage);
    for (int i = 0; i < 5; i++)
        cr_assert_eq(data[i], expected[i], "element %d", i);
    cr_assert_not_null(f, "%s", last_error());
    cr_assert_float_eq(((const double *)storage_data(f->storage))[0], sqrt(2.0), 1e-12);
    cr_assert_float_eq(((const double *)storage_data(f->storage))[1], 3.0, 1e-12);
    tensor_release(f);
    tensor_release(y);
    tensor_release(x);
    tensor_release(r);
}

Test(tensor_binary_ops, pow_of_minus_one_with_negative_exponent)
{
    const int64_t a[2] = {-1, 1};
    const int64_t b[2] = {-3, -4};
    tensor_t *x = make(DT_INT64, a, sizeof(a), 2);
    tensor_t *y = make(DT_INT64, b, sizeof(b), 2);
    tensor_t *r = tensor_pow(x, y);
    const int64_t *data = NULL;

    cr_assert_not_null(r, "%s", last_error());
    data = storage_data(r->storage);
    cr_assert_eq(data[0], -1);
    cr_assert_eq(data[1], 1);
    tensor_release(r);
    tensor_release(y);
    tensor_release(x);
}

Test(tensor_binary_ops, errors_name_the_calling_function)
{
    const int32_t a[2] = {1, 2};
    const int32_t b[3] = {1, 2, 3};
    tensor_t *x = make(DT_INT32, a, sizeof(a), 2);
    tensor_t *y = make(DT_INT32, b, sizeof(b), 3);

    cr_assert_null(tensor_sub(x, NULL));
    cr_assert_str_eq(last_error(), "tensor_sub: a or b is not valid");
    cr_assert_null(tensor_mul(x, y));
    cr_assert_str_eq(last_error(),
        "tensor_mul: shape mismatch (ndim 1 and 1, or different sizes)");
    cr_assert_null(tensor_pow(NULL, x));
    cr_assert_str_eq(last_error(), "tensor_pow: a or b is not valid");
    tensor_release(y);
    tensor_release(x);
}

Test(tensor_binary_ops, uint8_wraps_and_bool_follows_truthiness)
{
    const uint8_t a[2] = {0, 250};
    const uint8_t b[2] = {1, 10};
    tensor_t *x = make(DT_UINT8, a, sizeof(a), 2);
    tensor_t *y = make(DT_UINT8, b, sizeof(b), 2);
    tensor_t *s = tensor_sub(x, y);
    tensor_t *m = tensor_mul(x, y);
    const uint8_t *sd = NULL;
    const uint8_t *md = NULL;

    cr_assert_not_null(s, "%s", last_error());
    cr_assert_not_null(m, "%s", last_error());
    sd = storage_data(s->storage);
    md = storage_data(m->storage);
    cr_assert_eq(sd[0], 255);
    cr_assert_eq(sd[1], 240);
    cr_assert_eq(md[0], 0);
    cr_assert_eq(md[1], 196);
    tensor_release(m);
    tensor_release(s);
    tensor_release(y);
    tensor_release(x);
}

Test(tensor_binary_ops, bool_operands)
{
    const uint8_t a[2] = {1, 0};
    const uint8_t b[2] = {1, 0};
    tensor_t *x = make(DT_BOOL, a, sizeof(a), 2);
    tensor_t *y = make(DT_BOOL, b, sizeof(b), 2);
    tensor_t *m = tensor_mul(x, y);
    tensor_t *p = tensor_pow(x, y);

    cr_assert_not_null(m, "%s", last_error());
    cr_assert_not_null(p, "%s", last_error());
    cr_assert_eq(m->dtype, DT_BOOL);
    cr_assert_eq(((const uint8_t *)storage_data(m->storage))[0], 1);
    cr_assert_eq(((const uint8_t *)storage_data(m->storage))[1], 0);
    cr_assert_eq(((const uint8_t *)storage_data(p->storage))[0], 1);
    cr_assert_eq(((const uint8_t *)storage_data(p->storage))[1], 1, "0 ** 0 is 1");
    tensor_release(p);
    tensor_release(m);
    tensor_release(y);
    tensor_release(x);
}

Test(tensor_binary_ops, every_operation_accepts_scalars_and_empty_tensors)
{
    tensor_t *(*ops[6])(const tensor_t *, const tensor_t *) = {tensor_add,
        tensor_sub, tensor_mul, tensor_div, tensor_mod, tensor_pow};
    const double v = 3.0;
    const uint64_t empty[2] = {2, 0};
    tensor_t *s = tensor_full(0, NULL, 0, DT_FLOAT64, &v);
    tensor_t *e = tensor_new(2, empty, 2, DT_FLOAT32);

    cr_assert_not_null(s, "%s", last_error());
    cr_assert_not_null(e, "%s", last_error());
    for (int i = 0; i < 6; i++){
        tensor_t *rs = ops[i](s, s);
        tensor_t *re = ops[i](e, e);

        cr_assert_not_null(rs, "op %d: %s", i, last_error());
        cr_assert_eq(tensor_ndim(rs), 0);
        cr_assert_not_null(re, "op %d: %s", i, last_error());
        cr_assert_eq(tensor_numel(re), 0);
        tensor_release(re);
        tensor_release(rs);
    }
    tensor_release(e);
    tensor_release(s);
}

Test(tensor_binary_ops, works_on_the_maximum_number_of_dimensions)
{
    const uint64_t shape[MAX_NDIM] = {2, 2, 2, 2, 2, 2, 2, 2};
    const int32_t one = 1;
    const int32_t two = 2;
    tensor_t *x = tensor_full(MAX_NDIM, shape, MAX_NDIM, DT_INT32, &one);
    tensor_t *y = tensor_full(MAX_NDIM, shape, MAX_NDIM, DT_INT32, &two);
    tensor_t *r = NULL;
    const int32_t *data = NULL;

    cr_assert_not_null(x, "%s", last_error());
    cr_assert_not_null(y, "%s", last_error());
    r = tensor_add(x, y);
    cr_assert_not_null(r, "%s", last_error());
    cr_assert_eq(tensor_numel(r), 256);
    data = storage_data(r->storage);
    for (int i = 0; i < 256; i++)
        cr_assert_eq(data[i], 3, "element %d", i);
    tensor_release(r);
    tensor_release(y);
    tensor_release(x);
}

Test(tensor_binary_ops, different_ndim_is_a_shape_mismatch)
{
    const int32_t a[4] = {1, 2, 3, 4};
    const uint64_t s2[2] = {2, 2};
    tensor_t *x = make(DT_INT32, a, sizeof(a), 4);
    tensor_t *y = tensor_from_data(a, sizeof(a), 2, s2, 2, DT_INT32);

    cr_assert_not_null(y, "%s", last_error());
    cr_assert_null(tensor_add(x, y));
    cr_assert_str_eq(last_error(),
        "tensor_add: shape mismatch (ndim 1 and 2, or different sizes)");
    tensor_release(y);
    tensor_release(x);
}

Test(tensor_binary_ops, non_contiguous_operands_of_different_dtypes)
{
    const int32_t a[6] = {1, 2, 3, 4, 5, 6};
    const double b[6] = {10, 20, 30, 40, 50, 60};
    const uint64_t shape[2] = {2, 3};
    const uint64_t swapped[2] = {3, 2};
    const uint64_t strides[2] = {1, 3};
    tensor_t *x = tensor_from_data(a, sizeof(a), 2, shape, 2, DT_INT32);
    tensor_t *y = tensor_from_data(b, sizeof(b), 2, swapped, 2, DT_FLOAT64);
    tensor_t *t = tensor_view(x, 2, swapped, 2, strides, 0);
    tensor_t *r = NULL;
    const double expected[6] = {11, 24, 32, 45, 53, 66};

    cr_assert_not_null(t, "%s", last_error());
    r = tensor_add(t, y);
    cr_assert_not_null(r, "%s", last_error());
    cr_assert_eq(r->dtype, DT_FLOAT64);
    for (int i = 0; i < 6; i++)
        cr_assert_eq(((const double *)storage_data(r->storage))[i], expected[i], "element %d", i);
    tensor_release(r);
    tensor_release(t);
    tensor_release(y);
    tensor_release(x);
}
