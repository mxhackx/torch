/*
** EPITECH PROJECT, 2026
** tensor_backend
** File description:
** stats_percentile, stats_quantile, stats_quartile and stats_median unit tests
*/
#include "main.h"
#include "../../src/stats/include/proto.h"
#include <criterion/criterion.h>
#include <math.h>
#include <string.h>

static const double rows[10] = {1, 2, 3, 4, 100, 10, 20, 30, 40, 50};

static tensor_t *make(const double *v, uint8_t ndim, const uint64_t *shape)
{
    size_t n = 1;
    tensor_t *t;

    for (uint8_t i = 0; i < ndim; i++)
        n *= shape[i];
    t = tensor_from_data(v, n * sizeof(double), ndim, shape, DT_FLOAT64);
    cr_assert_not_null(t, "%s", last_error());
    return t;
}

static void expect_f64(tensor_t *t, uint8_t ndim, size_t n, const double *want)
{
    const double *got;

    cr_assert_not_null(t, "%s", last_error());
    cr_assert_eq(tensor_dtype(t), DT_FLOAT64);
    cr_assert_eq(tensor_ndim(t), ndim);
    cr_assert_eq(tensor_numel(t), n);
    got = tensor_const_data(t);
    for (size_t i = 0; i < n; i++)
        cr_assert_float_eq(got[i], want[i], 1e-9, "element %zu: %g, wanted %g", i, got[i], want[i]);
    tensor_release(t);
}

static void expect_error(tensor_t *t, const char *message)
{
    cr_assert_null(t);
    cr_assert_str_eq(last_error(), message);
}

Test(stats_percentile, linear_along_the_last_axis)
{
    const uint64_t shape[2] = {2, 5};
    const double want[2] = {2.2, 22.0};
    tensor_t *t = make(rows, 2, shape);

    expect_f64(stats_percentile(NULL, t, 30, 1, false, INTERP_LINEAR), 1, 2, want);
    tensor_release(t);
}

Test(stats_percentile, the_five_methods_at_p30)
{
    const uint64_t shape[2] = {2, 5};
    const double lower[2] = {2, 20};
    const double higher[2] = {3, 30};
    const double nearest[2] = {2, 20};
    const double midpoint[2] = {2.5, 25};
    tensor_t *t = make(rows, 2, shape);

    expect_f64(stats_percentile(NULL, t, 30, 1, false, INTERP_LOWER), 1, 2, lower);
    expect_f64(stats_percentile(NULL, t, 30, 1, false, INTERP_HIGHER), 1, 2, higher);
    expect_f64(stats_percentile(NULL, t, 30, 1, false, INTERP_NEAREST), 1, 2, nearest);
    expect_f64(stats_percentile(NULL, t, 30, 1, false, INTERP_MIDPOINT), 1, 2, midpoint);
    tensor_release(t);
}

Test(stats_percentile, nearest_rounds_half_up)
{
    const uint64_t shape[1] = {5};
    const double nearest[1] = {2};
    const double linear[1] = {1.5};
    tensor_t *t = make(rows, 1, shape);

    expect_f64(stats_percentile(NULL, t, 12.5, 0, false, INTERP_NEAREST), 0, 1, nearest);
    expect_f64(stats_percentile(NULL, t, 12.5, 0, false, INTERP_LINEAR), 0, 1, linear);
    tensor_release(t);
}

Test(stats_percentile, extremes_give_min_and_max)
{
    const uint64_t shape[2] = {2, 5};
    const double min[2] = {1, 10};
    const double max[2] = {100, 50};
    tensor_t *t = make(rows, 2, shape);

    expect_f64(stats_percentile(NULL, t, 0, 1, false, INTERP_HIGHER), 1, 2, min);
    expect_f64(stats_percentile(NULL, t, 100, 1, false, INTERP_HIGHER), 1, 2, max);
    expect_f64(stats_percentile(NULL, t, 100, 1, false, INTERP_LINEAR), 1, 2, max);
    tensor_release(t);
}

Test(stats_percentile, along_the_first_axis)
{
    const uint64_t shape[2] = {2, 5};
    const double want[5] = {5.5, 11, 16.5, 22, 75};
    tensor_t *t = make(rows, 2, shape);

    expect_f64(stats_percentile(NULL, t, 50, 0, false, INTERP_LINEAR), 1, 5, want);
    expect_f64(stats_percentile(NULL, t, 50, -2, false, INTERP_LINEAR), 1, 5, want);
    tensor_release(t);
}

Test(stats_percentile, keepdim_and_negative_axis)
{
    const uint64_t shape[2] = {2, 5};
    const double want[2] = {3, 30};
    tensor_t *t = make(rows, 2, shape);
    tensor_t *k = stats_percentile(NULL, t, 50, -1, true, INTERP_LINEAR);

    cr_assert_not_null(k, "%s", last_error());
    cr_assert_eq(tensor_ndim(k), 2);
    cr_assert_eq(tensor_numel(k), 2);
    cr_assert_eq(k->shape[0], 2);
    cr_assert_eq(k->shape[1], 1);
    cr_assert_float_eq(((const double *)tensor_const_data(k))[1], want[1], 1e-9);
    tensor_release(k);
    tensor_release(t);
}

Test(stats_percentile, three_dimensions)
{
    double v[24];
    const uint64_t shape[3] = {2, 3, 4};
    const double axis0[12] = {6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17};
    const double axis1[8] = {4, 5, 6, 7, 16, 17, 18, 19};
    const double axis2[6] = {1.5, 5.5, 9.5, 13.5, 17.5, 21.5};
    tensor_t *t;

    for (int i = 0; i < 24; i++)
        v[i] = i;
    t = make(v, 3, shape);
    expect_f64(stats_percentile(NULL, t, 50, 0, false, INTERP_LINEAR), 2, 12, axis0);
    expect_f64(stats_percentile(NULL, t, 50, 1, false, INTERP_LINEAR), 2, 8, axis1);
    expect_f64(stats_percentile(NULL, t, 50, 2, false, INTERP_LINEAR), 2, 6, axis2);
    tensor_release(t);
}

Test(stats_percentile, axis_of_size_one_returns_the_value)
{
    const uint64_t shape[2] = {3, 1};
    const double v[3] = {7, 8, 9};
    tensor_t *t = make(v, 2, shape);

    expect_f64(stats_percentile(NULL, t, 73, 1, false, INTERP_LINEAR), 1, 3, v);
    tensor_release(t);
}

Test(stats_percentile, transposed_view)
{
    const uint64_t shape[2] = {2, 5};
    const double want[2] = {2.2, 22.0};
    tensor_t *t = make(rows, 2, shape);
    tensor_t *tr = tensor_transpose(t, 0, 1);

    expect_f64(stats_percentile(NULL, tr, 30, 0, false, INTERP_LINEAR), 1, 2, want);
    tensor_release(tr);
    tensor_release(t);
}

Test(stats_percentile, result_dtype_follows_the_method)
{
    const int32_t v[5] = {1, 2, 3, 4, 100};
    const int64_t w[5] = {1, 2, 3, 4, 100};
    const uint64_t shape[1] = {5};
    tensor_t *a = tensor_from_data(v, sizeof(v), 1, shape, DT_INT32);
    tensor_t *b = tensor_from_data(w, sizeof(w), 1, shape, DT_INT64);
    tensor_t *r;

    r = stats_percentile(NULL, a, 50, 0, false, INTERP_LOWER);
    cr_assert_not_null(r, "%s", last_error());
    cr_assert_eq(tensor_dtype(r), DT_INT32);
    cr_assert_eq(*(const int32_t *)tensor_const_data(r), 3);
    tensor_release(r);
    r = stats_percentile(NULL, a, 50, 0, false, INTERP_LINEAR);
    cr_assert_not_null(r, "%s", last_error());
    cr_assert_eq(tensor_dtype(r), DT_FLOAT32);
    cr_assert_float_eq(*(const float *)tensor_const_data(r), 3.0f, 1e-6);
    tensor_release(r);
    r = stats_percentile(NULL, b, 25, 0, false, INTERP_MIDPOINT);
    cr_assert_not_null(r, "%s", last_error());
    cr_assert_eq(tensor_dtype(r), DT_FLOAT64);
    cr_assert_float_eq(*(const double *)tensor_const_data(r), 2.0, 1e-9);
    tensor_release(r);
    tensor_release(a);
    tensor_release(b);
}

Test(stats_percentile, nan_is_sorted_last)
{
    const double v[3] = {1, 2, NAN};
    const uint64_t shape[1] = {3};
    tensor_t *t = make(v, 1, shape);
    tensor_t *r;

    r = stats_percentile(NULL, t, 0, 0, false, INTERP_LINEAR);
    cr_assert_float_eq(*(const double *)tensor_const_data(r), 1.0, 1e-9);
    tensor_release(r);
    r = stats_percentile(NULL, t, 50, 0, false, INTERP_LINEAR);
    cr_assert_float_eq(*(const double *)tensor_const_data(r), 2.0, 1e-9);
    tensor_release(r);
    r = stats_percentile(NULL, t, 100, 0, false, INTERP_LINEAR);
    cr_assert(isnan(*(const double *)tensor_const_data(r)));
    tensor_release(r);
    tensor_release(t);
}

Test(stats_percentile, error_messages)
{
    const uint64_t shape[2] = {2, 5};
    const uint64_t zero[1] = {0};
    tensor_t *t = make(rows, 2, shape);
    tensor_t *empty = tensor_new(1, zero, DT_FLOAT64);

    expect_error(stats_percentile(NULL, NULL, 50, 0, false, INTERP_LINEAR),
        "stats_percentile: tensor is NULL");
    expect_error(stats_percentile("my_function", NULL, 50, 0, false, INTERP_LINEAR),
        "my_function: tensor is NULL");
    expect_error(stats_percentile(NULL, t, 101, 1, false, INTERP_LINEAR),
        "stats_percentile: invalid p got 101.000000 must be between [0, 100]");
    expect_error(stats_percentile(NULL, t, -1, 1, false, INTERP_LINEAR),
        "stats_percentile: invalid p got -1.000000 must be between [0, 100]");
    cr_assert_null(stats_percentile(NULL, t, NAN, 1, false, INTERP_LINEAR));
    cr_assert_not_null(strstr(last_error(), "stats_percentile: invalid p"));
    expect_error(stats_percentile(NULL, t, 50, 1, false, (interp_t)99),
        "stats_percentile: invalid method");
    expect_error(stats_percentile(NULL, t, 50, 2, false, INTERP_LINEAR),
        "stats_percentile: invalid axis got 2 must be between [-2, 2[");
    expect_error(stats_percentile(NULL, t, 50, -3, false, INTERP_LINEAR),
        "stats_percentile: invalid axis got -3 must be between [-2, 2[");
    cr_assert_not_null(empty, "%s", last_error());
    expect_error(stats_percentile(NULL, empty, 50, 0, false, INTERP_LINEAR),
        "stats_percentile: tensor is empty");
    tensor_release(empty);
    tensor_release(t);
}

Test(stats_quantile, matches_the_percentile)
{
    const uint64_t shape[2] = {2, 5};
    const double q25[2] = {2, 20};
    const double max[2] = {100, 50};
    tensor_t *t = make(rows, 2, shape);

    expect_f64(stats_quantile(t, 0.25, 1, false, INTERP_LINEAR), 1, 2, q25);
    expect_f64(stats_quantile(t, 1.0, 1, false, INTERP_LINEAR), 1, 2, max);
    tensor_release(t);
}

Test(stats_quantile, q_outside_zero_one_is_refused)
{
    const uint64_t shape[2] = {2, 5};
    tensor_t *t = make(rows, 2, shape);

    expect_error(stats_quantile(t, 1.5, 1, false, INTERP_LINEAR),
        "stats_quantile: invalid q got 1.500000 must be between [0, 1]");
    expect_error(stats_quantile(t, -0.1, 1, false, INTERP_LINEAR),
        "stats_quantile: invalid q got -0.100000 must be between [0, 1]");
    cr_assert_null(stats_quantile(t, NAN, 1, false, INTERP_LINEAR));
    cr_assert_not_null(strstr(last_error(), "stats_quantile: invalid q"));
    expect_error(stats_quantile(NULL, 0.5, 1, false, INTERP_LINEAR),
        "stats_quantile: tensor is NULL");
    tensor_release(t);
}

Test(stats_quartile, one_two_and_three)
{
    const uint64_t shape[1] = {5};
    const double q1[1] = {2};
    const double q2[1] = {3};
    const double q3[1] = {4};
    tensor_t *t = make(rows, 1, shape);

    expect_f64(stats_quartile(t, 1, 0, false, INTERP_LINEAR), 0, 1, q1);
    expect_f64(stats_quartile(t, 2, 0, false, INTERP_LINEAR), 0, 1, q2);
    expect_f64(stats_quartile(t, 3, 0, false, INTERP_LINEAR), 0, 1, q3);
    tensor_release(t);
}

Test(stats_quartile, n_outside_one_to_three_is_refused)
{
    const uint64_t shape[1] = {5};
    tensor_t *t = make(rows, 1, shape);

    expect_error(stats_quartile(t, 0, 0, false, INTERP_LINEAR),
        "stats_quartile: invalid n got 0 must be 1, 2 or 3");
    expect_error(stats_quartile(t, 4, 0, false, INTERP_LINEAR),
        "stats_quartile: invalid n got 4 must be 1, 2 or 3");
    tensor_release(t);
}

Test(stats_median, odd_and_even_sizes)
{
    const double even[4] = {1, 2, 3, 4};
    const uint64_t shape4[1] = {4};
    const uint64_t shape5[2] = {2, 5};
    const double want_even[1] = {2.5};
    const double want_rows[2] = {3, 30};
    tensor_t *a = make(even, 1, shape4);
    tensor_t *b = make(rows, 2, shape5);

    expect_f64(stats_median(a, 0, false), 0, 1, want_even);
    expect_f64(stats_median(b, 1, false), 1, 2, want_rows);
    expect_error(stats_median(NULL, 0, false), "stats_median: tensor is NULL");
    tensor_release(a);
    tensor_release(b);
}
