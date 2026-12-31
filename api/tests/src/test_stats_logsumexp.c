/*
** EPITECH PROJECT, 2026
** tensor_backend
** File description:
** stats_logsumexp unit tests
*/
#include "main.h"
#include "../../src/stats/include/proto.h"
#include <criterion/criterion.h>
#include <math.h>
#include <string.h>

static double at(const tensor_t *t, int64_t i)
{
    int64_t idx[1] = {i};
    union { float f; double d; } v = {0};

    cr_assert(tensor_get(t, idx, tensor_ndim(t) == 0 ? 0 : 1, &v), "%s", last_error());
    return tensor_dtype(t) == DT_FLOAT32 ? (double)v.f : v.d;
}

static tensor_t *vec(const double *values, uint64_t n)
{
    tensor_t *t = tensor_from_data(values, n * sizeof(double), 1, &n, DT_FLOAT64);

    cr_assert_not_null(t, "%s", last_error());
    return t;
}

/* [[0, 1, 2], [3, 4, 5]] */
static tensor_t *matrix(void)
{
    const double data[6] = {0, 1, 2, 3, 4, 5};
    const uint64_t shape[2] = {2, 3};
    tensor_t *t = tensor_from_data(data, sizeof(data), 2, shape, DT_FLOAT64);

    cr_assert_not_null(t, "%s", last_error());
    return t;
}

Test(stats_logsumexp, small_example)
{
    const double v[3] = {1, 2, 3};
    tensor_t *t = vec(v, 3);
    tensor_t *r = stats_logsumexp(t, 0, false);

    cr_assert_not_null(r, "%s", last_error());
    cr_assert_eq(tensor_ndim(r), 0);
    cr_assert_float_eq(at(r, 0), 3.40760596444438, 1e-12);
    tensor_release(r);
    tensor_release(t);
}

Test(stats_logsumexp, large_values_do_not_overflow)
{
    const double v[2] = {1000, 1000};
    tensor_t *t = vec(v, 2);
    tensor_t *r = stats_logsumexp(t, 0, false);

    cr_assert_not_null(r, "%s", last_error());
    cr_assert_float_eq(at(r, 0), 1000.6931471805599, 1e-9);
    tensor_release(r);
    tensor_release(t);
}

Test(stats_logsumexp, very_negative_values_do_not_underflow)
{
    const double v[2] = {-1000, -1000};
    tensor_t *t = vec(v, 2);
    tensor_t *r = stats_logsumexp(t, 0, false);

    cr_assert_not_null(r, "%s", last_error());
    cr_assert_float_eq(at(r, 0), -999.3068528194401, 1e-9);
    tensor_release(r);
    tensor_release(t);
}

Test(stats_logsumexp, single_element_is_itself)
{
    const double v[1] = {-7.5};
    tensor_t *t = vec(v, 1);
    tensor_t *r = stats_logsumexp(t, 0, false);

    cr_assert_float_eq(at(r, 0), -7.5, 1e-12);
    tensor_release(r);
    tensor_release(t);
}

Test(stats_logsumexp, infinities_and_nan)
{
    const double all_minf[2] = {-INFINITY, -INFINITY};
    const double with_inf[2] = {INFINITY, 1};
    const double mixed[3] = {-INFINITY, 0, 0};
    const double with_nan[3] = {1, NAN, 2};
    tensor_t *a = vec(all_minf, 2);
    tensor_t *b = vec(with_inf, 2);
    tensor_t *c = vec(mixed, 3);
    tensor_t *d = vec(with_nan, 3);
    tensor_t *r;

    r = stats_logsumexp(a, 0, false);
    cr_assert(at(r, 0) < 0 && isinf(at(r, 0)));
    tensor_release(r);
    r = stats_logsumexp(b, 0, false);
    cr_assert(at(r, 0) > 0 && isinf(at(r, 0)));
    tensor_release(r);
    r = stats_logsumexp(c, 0, false);
    cr_assert_float_eq(at(r, 0), log(2.0), 1e-12);
    tensor_release(r);
    r = stats_logsumexp(d, 0, false);
    cr_assert(isnan(at(r, 0)));
    tensor_release(r);
    tensor_release(a);
    tensor_release(b);
    tensor_release(c);
    tensor_release(d);
}

Test(stats_logsumexp, matrix_axis_one)
{
    tensor_t *t = matrix();
    tensor_t *r = stats_logsumexp(t, 1, false);

    cr_assert_not_null(r, "%s", last_error());
    cr_assert_eq(tensor_ndim(r), 1);
    cr_assert_eq(tensor_numel(r), 2);
    cr_assert_float_eq(at(r, 0), 2.40760596444438, 1e-12);
    cr_assert_float_eq(at(r, 1), 5.407605964444381, 1e-12);
    tensor_release(r);
    tensor_release(t);
}

Test(stats_logsumexp, matrix_axis_zero_and_negative_axis)
{
    tensor_t *t = matrix();
    tensor_t *r = stats_logsumexp(t, 0, false);
    tensor_t *n = stats_logsumexp(t, -2, false);

    cr_assert_not_null(r, "%s", last_error());
    cr_assert_eq(tensor_numel(r), 3);
    cr_assert_float_eq(at(r, 0), 3.048587351573742, 1e-12);
    cr_assert_float_eq(at(r, 1), 4.048587351573742, 1e-12);
    cr_assert_float_eq(at(r, 2), 5.048587351573742, 1e-12);
    cr_assert(tensor_equal_exact(r, n));
    tensor_release(n);
    tensor_release(r);
    tensor_release(t);
}

Test(stats_logsumexp, keepdim_keeps_a_dimension_of_one)
{
    tensor_t *t = matrix();
    tensor_t *r = stats_logsumexp(t, 1, true);

    cr_assert_not_null(r, "%s", last_error());
    cr_assert_eq(tensor_ndim(r), 2);
    cr_assert_eq(tensor_shape(r)[0], 2);
    cr_assert_eq(tensor_shape(r)[1], 1);
    tensor_release(r);
    r = stats_logsumexp(t, 0, true);
    cr_assert_eq(tensor_shape(r)[0], 1);
    cr_assert_eq(tensor_shape(r)[1], 3);
    tensor_release(r);
    tensor_release(t);
}

Test(stats_logsumexp, three_dimensions_middle_axis)
{
    const double data[6] = {0, 1, 2, 3, 4, 5};
    const uint64_t shape[3] = {1, 3, 2};
    tensor_t *t = tensor_from_data(data, sizeof(data), 3, shape, DT_FLOAT64);
    tensor_t *r = stats_logsumexp(t, 1, false);
    int64_t first[2] = {0, 0};
    int64_t second[2] = {0, 1};
    double a = 0;
    double b = 0;

    cr_assert_eq(tensor_ndim(r), 2);
    cr_assert(tensor_get(r, first, 2, &a));
    cr_assert(tensor_get(r, second, 2, &b));
    cr_assert_float_eq(a, 4.142931628499899, 1e-12);
    cr_assert_float_eq(b, 5.142931628499899, 1e-12);
    tensor_release(r);
    tensor_release(t);
}

Test(stats_logsumexp, view_with_strides)
{
    tensor_t *t = matrix();
    tensor_t *tr = tensor_transpose(t, 0, 1);
    tensor_t *r = stats_logsumexp(tr, 0, false);

    cr_assert_not_null(r, "%s", last_error());
    cr_assert_float_eq(at(r, 0), 2.40760596444438, 1e-12);
    cr_assert_float_eq(at(r, 1), 5.407605964444381, 1e-12);
    tensor_release(r);
    tensor_release(tr);
    tensor_release(t);
}

Test(stats_logsumexp, output_dtypes)
{
    const float f[2] = {1.0f, 2.0f};
    const int32_t i[2] = {1, 2};
    uint64_t shape[1] = {2};
    tensor_t *tf = tensor_from_data(f, sizeof(f), 1, shape, DT_FLOAT32);
    tensor_t *ti = tensor_from_data(i, sizeof(i), 1, shape, DT_INT32);
    tensor_t *rf = stats_logsumexp(tf, 0, false);
    tensor_t *ri = stats_logsumexp(ti, 0, false);

    cr_assert_not_null(rf, "%s", last_error());
    cr_assert_not_null(ri, "%s", last_error());
    cr_assert_eq(tensor_dtype(rf), DT_FLOAT32);
    cr_assert_eq(tensor_dtype(ri), DT_FLOAT64);
    cr_assert_float_eq(at(rf, 0), 2.3132617, 1e-5);
    cr_assert_float_eq(at(ri, 0), 2.313261687518223, 1e-12);
    tensor_release(rf);
    tensor_release(ri);
    tensor_release(tf);
    tensor_release(ti);
}

Test(stats_logsumexp, other_dimensions_may_be_empty)
{
    const uint64_t shape[2] = {0, 3};
    tensor_t *t = tensor_zeros(2, shape, DT_FLOAT64);
    tensor_t *r = stats_logsumexp(t, 1, false);

    cr_assert_not_null(r, "%s", last_error());
    cr_assert_eq(tensor_numel(r), 0);
    tensor_release(r);
    tensor_release(t);
}

Test(stats_logsumexp, errors)
{
    tensor_t *t = matrix();
    const uint64_t shape[2] = {2, 0};
    tensor_t *empty = tensor_zeros(2, shape, DT_FLOAT64);

    clear_error();
    cr_assert_null(stats_logsumexp(NULL, 0, false));
    cr_assert_not_null(strstr(last_error(), "stats_logsumexp: tensor is NULL"));
    cr_assert_null(stats_logsumexp(t, 2, false));
    cr_assert_not_null(strstr(last_error(), "stats_logsumexp: axis 2 out of range"));
    cr_assert_null(stats_logsumexp(t, -3, false));
    cr_assert_null(stats_logsumexp(empty, 1, false));
    cr_assert_not_null(strstr(last_error(), "stats_logsumexp"));
    tensor_release(empty);
    tensor_release(t);
}
