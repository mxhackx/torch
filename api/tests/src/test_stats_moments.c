/*
** EPITECH PROJECT, 2026
** tensor_backend
** File description:
** stats_moment, skew, kurtosis, cumulative functions, cov, pearson and linregress unit tests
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

static void expect_f64(tensor_t *t, size_t n, const double *want)
{
    const double *got;

    cr_assert_not_null(t, "%s", last_error());
    cr_assert_eq(tensor_dtype(t), DT_FLOAT64);
    cr_assert_eq(tensor_numel(t), n);
    got = tensor_const_data(t);
    for (size_t i = 0; i < n; i++)
        cr_assert_float_eq(got[i], want[i], 1e-9, "element %zu: %g, wanted %g", i, got[i], want[i]);
    tensor_release(t);
}

static const double sample[5] = {1, 2, 3, 4, 10};

Test(stats_moment, about_the_mean_and_a_value)
{
    tensor_t *t = vec(sample, 5);
    const double m2[1] = {10.0};
    const double m3[1] = {36.0};
    const double raw[1] = {220.0};

    expect_f64(stats_moment(t, NULL, 2, CENTER_MEAN, 0, 0, false), 1, m2);
    expect_f64(stats_moment(t, NULL, 3, CENTER_MEAN, 0, 0, false), 1, m3);
    expect_f64(stats_moment(t, NULL, 3, CENTER_CUSTOM_VALUE, 0.0, -1, false), 1, raw);
    tensor_release(t);
}

Test(stats_moment, weighted_mean_center_and_integers)
{
    const double w[5] = {1, 1, 1, 1, 0};
    const int32_t ints[4] = {1, 2, 3, 4};
    const uint64_t n = 4;
    const double want[1] = {1.25};
    const double want_int[1] = {1.25};
    tensor_t *t = vec(sample, 5);
    tensor_t *weights = vec(w, 5);
    tensor_t *i = tensor_from_data(ints, sizeof(ints), 1, &n, DT_INT32);

    expect_f64(stats_moment(t, weights, 2, CENTER_MEAN, 0, 0, false), 1, want);
    expect_f64(stats_moment(i, NULL, 2, CENTER_MEAN, 0, 0, false), 1, want_int);
    tensor_release(t);
    tensor_release(weights);
    tensor_release(i);
}

Test(stats_moment, errors)
{
    tensor_t *t = vec(sample, 5);

    cr_assert_null(stats_moment(t, NULL, -1, CENTER_MEAN, 0, 0, false));
    cr_assert_not_null(strstr(last_error(), "stats_moment: invalid order got -1"));
    cr_assert_null(stats_moment(t, NULL, 2, CENTER_MEAN, 0, 3, false));
    cr_assert_not_null(strstr(last_error(), "stats_moment: invalid axis"));
    cr_assert_null(stats_moment(NULL, NULL, 2, CENTER_MEAN, 0, 0, false));
    tensor_release(t);
}

Test(stats_skew, and_kurtosis)
{
    tensor_t *t = vec(sample, 5);
    const double skew[1] = {36.0 / pow(10.0, 1.5)};
    const double kurt[1] = {278.8 / 100.0 - 3.0};

    expect_f64(stats_skew(t, 0, false), 1, skew);
    expect_f64(stats_kurtosis(t, 0, false), 1, kurt);
    tensor_release(t);
}

Test(stats_skew, symmetric_and_constant)
{
    const double sym[5] = {1, 2, 3, 4, 5};
    const double flat[3] = {2, 2, 2};
    const double zero[1] = {0.0};
    tensor_t *a = vec(sym, 5);
    tensor_t *b = vec(flat, 3);
    tensor_t *out;

    expect_f64(stats_skew(a, 0, false), 1, zero);
    out = stats_skew(b, 0, false);
    cr_assert_not_null(out);
    cr_assert(isnan(((const double *)tensor_const_data(out))[0]));
    tensor_release(out);
    cr_assert_null(stats_kurtosis(a, 4, false));
    cr_assert_not_null(strstr(last_error(), "stats_kurtosis: invalid axis"));
    tensor_release(a);
    tensor_release(b);
}

Test(stats_cum, sum_prod_max_min)
{
    const double v[5] = {3, 1, 4, 1, 5};
    const double sum[5] = {3, 4, 8, 9, 14};
    const double prod[5] = {3, 3, 12, 12, 60};
    const double max[5] = {3, 3, 4, 4, 5};
    const double min[5] = {3, 1, 1, 1, 1};
    tensor_t *t = vec(v, 5);

    expect_f64(stats_cumsum(t, 0), 5, sum);
    expect_f64(stats_cumprod(t, 0), 5, prod);
    expect_f64(stats_cummax(t, 0), 5, max);
    expect_f64(stats_cummin(t, 0), 5, min);
    tensor_release(t);
}

Test(stats_cum, descending_sum)
{
    const double v[3] = {1, 2, 3};
    const double want[3] = {6, 5, 3};
    tensor_t *t = vec(v, 3);

    expect_f64(stats_cumsum_desc(t, 0), 3, want);
    tensor_release(t);
}

Test(stats_cum, matrix_axes)
{
    const double v[4] = {1, 2, 3, 4};
    const double rows[4] = {1, 2, 4, 6};
    const double cols[4] = {1, 3, 3, 7};
    tensor_t *m = mat(v, 2, 2);

    expect_f64(stats_cumsum(m, 0), 4, rows);
    expect_f64(stats_cumsum(m, 1), 4, cols);
    expect_f64(stats_cumsum(m, -1), 4, cols);
    tensor_release(m);
}

Test(stats_cum, integers_keep_integers)
{
    const int32_t v[4] = {1, 2, 3, 4};
    const int32_t w[3] = {2, 9, 4};
    const uint64_t n = 4;
    const uint64_t k = 3;
    tensor_t *t = tensor_from_data(v, sizeof(v), 1, &n, DT_INT32);
    tensor_t *u = tensor_from_data(w, sizeof(w), 1, &k, DT_INT32);
    tensor_t *sum = stats_cumsum(t, 0);
    tensor_t *max = stats_cummax(u, 0);
    const int64_t *s;
    const int32_t *m;

    cr_assert_not_null(sum, "%s", last_error());
    cr_assert_eq(tensor_dtype(sum), DT_INT64);
    s = tensor_const_data(sum);
    cr_assert_eq(s[3], 10);
    cr_assert_not_null(max, "%s", last_error());
    cr_assert_eq(tensor_dtype(max), DT_INT32);
    m = tensor_const_data(max);
    cr_assert_eq(m[0], 2);
    cr_assert_eq(m[1], 9);
    cr_assert_eq(m[2], 9);
    tensor_release(sum);
    tensor_release(max);
    tensor_release(t);
    tensor_release(u);
}

Test(stats_cum, errors)
{
    const double v[2] = {1, 2};
    tensor_t *t = vec(v, 2);

    cr_assert_null(stats_cumsum(t, 1));
    cr_assert_not_null(strstr(last_error(), "stats_cumsum: invalid axis got 1"));
    cr_assert_null(stats_cumsum_desc(NULL, 0));
    cr_assert_not_null(strstr(last_error(), "stats_cumsum_desc"));
    tensor_release(t);
}

Test(stats_cov, values_and_ddof)
{
    const double x[4] = {1, 2, 3, 4};
    const double y[4] = {2, 4, 6, 8};
    const double pop[1] = {2.5};
    const double sample_cov[1] = {10.0 / 3.0};
    tensor_t *a = vec(x, 4);
    tensor_t *b = vec(y, 4);

    expect_f64(stats_cov(a, b, 0), 1, pop);
    expect_f64(stats_cov(a, b, 1), 1, sample_cov);
    tensor_release(a);
    tensor_release(b);
}

Test(stats_cov, errors)
{
    const double x[4] = {1, 2, 3, 4};
    const double y[3] = {1, 2, 3};
    const double s[2][2] = {{1, 2}, {3, 4}};
    tensor_t *a = vec(x, 4);
    tensor_t *b = vec(y, 3);
    tensor_t *m = mat(&s[0][0], 2, 2);

    cr_assert_null(stats_cov(a, b, 0));
    cr_assert_not_null(strstr(last_error(), "stats_cov: x and y must have the same non-zero length"));
    cr_assert_null(stats_cov(a, a, 4));
    cr_assert_not_null(strstr(last_error(), "stats_cov: invalid ddof got 4"));
    cr_assert_null(stats_cov(a, a, -1));
    cr_assert_null(stats_cov(m, m, 0));
    cr_assert_not_null(strstr(last_error(), "must be 1D"));
    cr_assert_null(stats_cov(NULL, a, 0));
    tensor_release(a);
    tensor_release(b);
    tensor_release(m);
}

Test(stats_pearson, perfect_and_constant)
{
    const double x[4] = {1, 2, 3, 4};
    const double up[4] = {2, 4, 6, 8};
    const double down[4] = {8, 6, 4, 2};
    const double flat[4] = {5, 5, 5, 5};
    const double one[1] = {1.0};
    const double minus[1] = {-1.0};
    tensor_t *a = vec(x, 4);
    tensor_t *b = vec(up, 4);
    tensor_t *c = vec(down, 4);
    tensor_t *d = vec(flat, 4);
    tensor_t *out;

    expect_f64(stats_pearson(a, b), 1, one);
    expect_f64(stats_pearson(a, c), 1, minus);
    out = stats_pearson(a, d);
    cr_assert_not_null(out);
    cr_assert(isnan(((const double *)tensor_const_data(out))[0]));
    tensor_release(out);
    tensor_release(a);
    tensor_release(b);
    tensor_release(c);
    tensor_release(d);
}

Test(stats_linregress, line_and_errors)
{
    const double x[4] = {0, 1, 2, 3};
    const double y[4] = {1, 3, 5, 7};
    const double flat[4] = {2, 2, 2, 2};
    double slope = 0;
    double intercept = 0;
    tensor_t *a = vec(x, 4);
    tensor_t *b = vec(y, 4);
    tensor_t *c = vec(flat, 4);

    cr_assert(stats_linregress(a, b, &slope, &intercept), "%s", last_error());
    cr_assert_float_eq(slope, 2.0, 1e-9);
    cr_assert_float_eq(intercept, 1.0, 1e-9);
    cr_assert_not(stats_linregress(c, b, &slope, &intercept));
    cr_assert_not_null(strstr(last_error(), "stats_linregress: x has zero variance"));
    cr_assert_not(stats_linregress(a, b, NULL, &intercept));
    cr_assert_not_null(strstr(last_error(), "stats_linregress: slope or intercept is NULL"));
    tensor_release(a);
    tensor_release(b);
    tensor_release(c);
}
