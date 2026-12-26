/*
** EPITECH PROJECT, 2026
** tensor_backend
** File description:
** stats_gmean, stats_hmean, stats_qmean and stats_weighted_var unit tests
*/
#include "main.h"
#include "../../src/stats/include/proto.h"
#include <criterion/criterion.h>
#include <math.h>
#include <string.h>

static tensor_t *vec(const double *v, uint64_t n)
{
    tensor_t *t = tensor_from_data(v, n * sizeof(*v), 1, &n, DT_FLOAT64);

    cr_assert_not_null(t, "%s", last_error());
    return t;
}

static tensor_t *mat(const double *v, uint64_t rows, uint64_t cols)
{
    const uint64_t shape[2] = {rows, cols};
    tensor_t *t = tensor_from_data(v, rows * cols * sizeof(*v), 2, shape, DT_FLOAT64);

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

Test(stats_gmean, without_weights)
{
    const double data[4] = {1, 2, 4, 8};
    const double want[1] = {sqrt(sqrt(64.0))};
    tensor_t *t = vec(data, 4);

    expect_f64(stats_gmean(t, NULL, 0, false), 0, 1, want);
    tensor_release(t);
}

Test(stats_gmean, with_weights)
{
    const double data[2] = {1, 4};
    const double w[2] = {1, 3};
    const double want[1] = {pow(4.0, 0.75)};
    tensor_t *t = vec(data, 2);
    tensor_t *weights = vec(w, 2);

    expect_f64(stats_gmean(t, weights, 0, false), 0, 1, want);
    tensor_release(weights);
    tensor_release(t);
}

Test(stats_gmean, axes_keepdim_and_broadcast_weights)
{
    const double data[6] = {1, 4, 16, 2, 2, 2};
    const double rows[2] = {4, 2};
    const double cols[3] = {sqrt(2), sqrt(8), sqrt(32)};
    const double w[1] = {5};
    tensor_t *t = mat(data, 2, 3);
    tensor_t *one = mat(w, 1, 1);
    tensor_t *k = stats_gmean(t, NULL, 1, true);

    expect_f64(stats_gmean(t, NULL, 1, false), 1, 2, rows);
    expect_f64(stats_gmean(t, NULL, 0, false), 1, 3, cols);
    expect_f64(stats_gmean(t, one, -1, false), 1, 2, rows);
    cr_assert_not_null(k, "%s", last_error());
    cr_assert_eq(tensor_ndim(k), 2);
    tensor_release(k);
    tensor_release(one);
    tensor_release(t);
}

Test(stats_gmean, int_input_gives_float64)
{
    const int32_t data[3] = {1, 4, 16};
    const uint64_t shape[1] = {3};
    const double want[1] = {4};
    tensor_t *t = tensor_from_data(data, sizeof(data), 1, shape, DT_INT32);

    cr_assert_not_null(t, "%s", last_error());
    expect_f64(stats_gmean(t, NULL, 0, false), 0, 1, want);
    tensor_release(t);
}

Test(stats_gmean, errors)
{
    const double bad[3] = {1, 0, 4};
    const double neg[2] = {-1, 4};
    const double nan_[2] = {NAN, 4};
    const double zero_w[2] = {0, 0};
    const double ok[2] = {1, 4};
    tensor_t *t0 = vec(bad, 3);
    tensor_t *t1 = vec(neg, 2);
    tensor_t *t2 = vec(nan_, 2);
    tensor_t *t3 = vec(ok, 2);
    tensor_t *w = vec(zero_w, 2);

    cr_assert_null(stats_gmean(t0, NULL, 0, false));
    cr_assert(strstr(last_error(), "stats_gmean: values must be strictly positive"), "%s", last_error());
    cr_assert_null(stats_gmean(t1, NULL, 0, false));
    cr_assert_null(stats_gmean(t2, NULL, 0, false));
    cr_assert_null(stats_gmean(t3, NULL, 1, false));
    cr_assert(strstr(last_error(), "stats_gmean: invalid axis got 1"), "%s", last_error());
    cr_assert_null(stats_gmean(t3, w, 0, false));
    cr_assert(strstr(last_error(), "stats_gmean: weights sum to zero"), "%s", last_error());
    cr_assert_null(stats_gmean(NULL, NULL, 0, false));
    cr_assert(strstr(last_error(), "stats_gmean"), "%s", last_error());
    tensor_release(w);
    tensor_release(t3);
    tensor_release(t2);
    tensor_release(t1);
    tensor_release(t0);
}

Test(stats_hmean, without_weights)
{
    const double data[3] = {1, 4, 4};
    const double want[1] = {2};
    tensor_t *t = vec(data, 3);

    expect_f64(stats_hmean(t, NULL, 0, false), 0, 1, want);
    tensor_release(t);
}

Test(stats_hmean, with_weights)
{
    const double data[3] = {1, 2, 4};
    const double w[3] = {1, 1, 2};
    const double want[1] = {2};
    tensor_t *t = vec(data, 3);
    tensor_t *weights = vec(w, 3);

    expect_f64(stats_hmean(t, weights, 0, false), 0, 1, want);
    tensor_release(weights);
    tensor_release(t);
}

Test(stats_hmean, axes_keepdim_and_broadcast_weights)
{
    const double data[6] = {1, 4, 4, 2, 2, 2};
    const double rows[2] = {2, 2};
    const double cols[3] = {4.0 / 3, 8.0 / 3, 8.0 / 3};
    const double w[1] = {5};
    tensor_t *t = mat(data, 2, 3);
    tensor_t *one = mat(w, 1, 1);
    tensor_t *k = stats_hmean(t, NULL, 1, true);

    expect_f64(stats_hmean(t, NULL, 1, false), 1, 2, rows);
    expect_f64(stats_hmean(t, NULL, 0, false), 1, 3, cols);
    expect_f64(stats_hmean(t, one, -1, false), 1, 2, rows);
    cr_assert_not_null(k, "%s", last_error());
    cr_assert_eq(tensor_ndim(k), 2);
    tensor_release(k);
    tensor_release(one);
    tensor_release(t);
}

Test(stats_hmean, int_input_and_errors)
{
    const int32_t data[3] = {1, 4, 4};
    const uint64_t shape[1] = {3};
    const double bad[2] = {0, 4};
    const double neg[2] = {-1, 4};
    const double zero_w[2] = {0, 0};
    const double want[1] = {2};
    tensor_t *i = tensor_from_data(data, sizeof(data), 1, shape, DT_INT32);
    tensor_t *t0 = vec(bad, 2);
    tensor_t *t1 = vec(neg, 2);
    tensor_t *w = vec(zero_w, 2);

    cr_assert_not_null(i, "%s", last_error());
    expect_f64(stats_hmean(i, NULL, 0, false), 0, 1, want);
    cr_assert_null(stats_hmean(t0, NULL, 0, false));
    cr_assert(strstr(last_error(), "stats_hmean: values must be strictly positive"), "%s", last_error());
    cr_assert_null(stats_hmean(t1, NULL, 0, false));
    cr_assert_null(stats_hmean(t1, NULL, 3, false));
    cr_assert(strstr(last_error(), "stats_hmean: invalid axis"), "%s", last_error());
    cr_assert_null(stats_hmean(NULL, NULL, 0, false));
    cr_assert_null(stats_hmean(t0, w, 0, false));
    tensor_release(w);
    tensor_release(t1);
    tensor_release(t0);
    tensor_release(i);
}

Test(stats_hmean, weights_sum_to_zero)
{
    const double data[2] = {1, 4};
    const double zero_w[2] = {0, 0};
    tensor_t *t = vec(data, 2);
    tensor_t *w = vec(zero_w, 2);

    cr_assert_null(stats_hmean(t, w, 0, false));
    cr_assert(strstr(last_error(), "stats_hmean: weights sum to zero"), "%s", last_error());
    tensor_release(w);
    tensor_release(t);
}

Test(stats_qmean, with_and_without_weights)
{
    const double data[2] = {3, 4};
    const double w[2] = {1, 3};
    const double plain[1] = {sqrt(12.5)};
    const double weighted[1] = {sqrt(57.0 / 4.0)};
    tensor_t *t = vec(data, 2);
    tensor_t *weights = vec(w, 2);

    expect_f64(stats_qmean(t, NULL, 0, false), 0, 1, plain);
    expect_f64(stats_qmean(t, weights, 0, false), 0, 1, weighted);
    tensor_release(weights);
    tensor_release(t);
}

Test(stats_qmean, negative_values_axes_and_int)
{
    const double data[6] = {-3, 4, 0, 1, 1, 1};
    const double rows[2] = {sqrt(25.0 / 3), 1};
    const double cols[3] = {sqrt(5), sqrt(8.5), sqrt(0.5)};
    const int32_t ints[2] = {3, 4};
    const uint64_t shape[1] = {2};
    const double want[1] = {sqrt(12.5)};
    tensor_t *t = mat(data, 2, 3);
    tensor_t *i = tensor_from_data(ints, sizeof(ints), 1, shape, DT_INT32);

    expect_f64(stats_qmean(t, NULL, 1, false), 1, 2, rows);
    expect_f64(stats_qmean(t, NULL, 0, false), 1, 3, cols);
    expect_f64(stats_qmean(i, NULL, 0, false), 0, 1, want);
    tensor_release(i);
    tensor_release(t);
}

Test(stats_qmean, errors)
{
    const double data[2] = {3, 4};
    const double zero_w[2] = {0, 0};
    tensor_t *t = vec(data, 2);
    tensor_t *w = vec(zero_w, 2);

    cr_assert_null(stats_qmean(t, NULL, 2, false));
    cr_assert(strstr(last_error(), "stats_qmean: invalid axis"), "%s", last_error());
    cr_assert_null(stats_qmean(NULL, NULL, 0, false));
    cr_assert(strstr(last_error(), "stats_qmean"), "%s", last_error());
    cr_assert_null(stats_qmean(t, w, 0, false));
    cr_assert(strstr(last_error(), "weights sum to zero"), "%s", last_error());
    tensor_release(w);
    tensor_release(t);
}

Test(stats_weighted_var, values_ddof_and_no_weights)
{
    const double data[3] = {1, 2, 3};
    const double w[3] = {1, 1, 2};
    const double equal[3] = {1, 1, 1};
    const double pop[1] = {0.6875};
    const double sample[1] = {2.75 / 3};
    const double plain[1] = {2.0 / 3};
    tensor_t *t = vec(data, 3);
    tensor_t *weights = vec(w, 3);
    tensor_t *ones = vec(equal, 3);

    expect_f64(stats_weighted_var(t, weights, 0, 0, false), 0, 1, pop);
    expect_f64(stats_weighted_var(t, weights, 1, 0, false), 0, 1, sample);
    expect_f64(stats_weighted_var(t, ones, 0, 0, false), 0, 1, plain);
    expect_f64(stats_weighted_var(t, NULL, 0, 0, false), 0, 1, plain);
    tensor_release(ones);
    tensor_release(weights);
    tensor_release(t);
}

Test(stats_weighted_var, axes_keepdim_broadcast_and_int)
{
    const double data[6] = {1, 2, 3, 2, 2, 2};
    const double w[3] = {1, 1, 2};
    const double rows[2] = {0.6875, 0};
    const double flat[2] = {2.0 / 3, 0};
    const double three[1] = {3};
    const int32_t ints[3] = {1, 2, 3};
    const double ones[3] = {1, 1, 1};
    const uint64_t shape[1] = {3};
    const double want[1] = {2.0 / 3};
    tensor_t *t = mat(data, 2, 3);
    tensor_t *weights = vec(w, 3);
    tensor_t *scalar = mat(three, 1, 1);
    tensor_t *i = tensor_from_data(ints, sizeof(ints), 1, shape, DT_INT32);
    tensor_t *o = vec(ones, 3);
    tensor_t *k = stats_weighted_var(t, weights, 0, 1, true);

    expect_f64(stats_weighted_var(t, weights, 0, -1, false), 1, 2, rows);
    expect_f64(stats_weighted_var(t, scalar, 0, 1, false), 1, 2, flat);
    expect_f64(stats_weighted_var(i, o, 0, 0, false), 0, 1, want);
    cr_assert_not_null(k, "%s", last_error());
    cr_assert_eq(tensor_ndim(k), 2);
    tensor_release(k);
    tensor_release(o);
    tensor_release(i);
    tensor_release(scalar);
    tensor_release(weights);
    tensor_release(t);
}

Test(stats_weighted_var, errors)
{
    const double data[3] = {1, 2, 3};
    const double w[3] = {1, 1, 2};
    const double zero[3] = {0, 0, 0};
    tensor_t *t = vec(data, 3);
    tensor_t *weights = vec(w, 3);
    tensor_t *zeros = vec(zero, 3);

    cr_assert_null(stats_weighted_var(t, weights, 4, 0, false));
    cr_assert(strstr(last_error(), "stats_weighted_var: sum of weights got 4 must be > ddof got 4"), "%s", last_error());
    cr_assert_null(stats_weighted_var(t, weights, 0, 1, false));
    cr_assert(strstr(last_error(), "stats_weighted_var: invalid axis"), "%s", last_error());
    cr_assert_null(stats_weighted_var(NULL, weights, 0, 0, false));
    cr_assert(strstr(last_error(), "stats_weighted_var"), "%s", last_error());
    cr_assert_null(stats_weighted_var(t, zeros, 0, 0, false));
    cr_assert(strstr(last_error(), "weights sum to zero"), "%s", last_error());
    tensor_release(zeros);
    tensor_release(weights);
    tensor_release(t);
}
