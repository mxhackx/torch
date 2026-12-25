/*
** EPITECH PROJECT, 2026
** tensor_backend
** File description:
** stats_ptp, count_nonzero, coefficient_of_variation and the scale functions unit tests
*/
#include "main.h"
#include "../../src/stats/include/proto.h"
#include <criterion/criterion.h>
#include <math.h>
#include <string.h>

static const double rows[10] = {1, 2, 3, 4, 100, 10, 20, 30, 40, 50};

static tensor_t *make(void)
{
    const uint64_t shape[2] = {2, 5};
    tensor_t *t = tensor_from_data(rows, sizeof(rows), 2, shape, DT_FLOAT64);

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

Test(stats_ptp, along_each_axis)
{
    const double row[2] = {99, 40};
    const double col[5] = {9, 18, 27, 36, 50};
    tensor_t *t = make();
    tensor_t *k = stats_ptp(t, 1, true);

    expect_f64(stats_ptp(t, 1, false), 1, 2, row);
    expect_f64(stats_ptp(t, 0, false), 1, 5, col);
    cr_assert_not_null(k, "%s", last_error());
    cr_assert_eq(tensor_ndim(k), 2);
    tensor_release(k);
    tensor_release(t);
}

Test(stats_ptp, errors)
{
    cr_assert_null(stats_ptp(NULL, 0, false));
    cr_assert(strstr(last_error(), "stats_ptp"), "%s", last_error());
}

Test(stats_count_nonzero, counts_per_line)
{
    const int32_t data[10] = {0, 1, 0, 2, 3, 0, 0, 0, 0, 5};
    const uint64_t shape[2] = {2, 5};
    const int64_t want[2] = {3, 1};
    tensor_t *t = tensor_from_data(data, sizeof(data), 2, shape, DT_INT32);
    tensor_t *c = stats_count_nonzero(t, 1, false);

    cr_assert_not_null(c, "%s", last_error());
    cr_assert_eq(tensor_dtype(c), DT_INT64);
    cr_assert_arr_eq(tensor_const_data(c), want, sizeof(want));
    tensor_release(c);
    tensor_release(t);
}

Test(stats_coefficient_of_variation, std_over_mean)
{
    const double want[2] = {sqrt(1522) / 22, sqrt(200) / 30};
    tensor_t *t = make();

    expect_f64(stats_coefficient_of_variation(t, 1, false), 1, 2, want);
    tensor_release(t);
}

Test(stats_zscore, centers_and_reduces_each_row)
{
    double want[10];
    tensor_t *t = make();
    tensor_t *z = stats_zscore(t, 0, 1);

    for (int i = 0; i < 5; i++) {
        want[i] = (rows[i] - 22) / sqrt(1522);
        want[5 + i] = (rows[5 + i] - 30) / sqrt(200);
    }
    cr_assert_not_null(z, "%s", last_error());
    cr_assert_eq(tensor_ndim(z), 2);
    expect_f64(z, 2, 10, want);
    tensor_release(t);
}

Test(stats_zscore, sample_ddof_and_constant_row)
{
    const double flat[3] = {5, 5, 5};
    const uint64_t shape[1] = {3};
    tensor_t *t = tensor_from_data(flat, sizeof(flat), 1, shape, DT_FLOAT64);
    tensor_t *z = stats_zscore(t, 1, 0);
    const double *got;

    cr_assert_not_null(z, "%s", last_error());
    got = tensor_const_data(z);
    cr_assert(isnan(got[0]), "0 / 0 must be NaN, got %g", got[0]);
    tensor_release(z);
    tensor_release(t);
    cr_assert_null(stats_zscore(NULL, 0, 0));
    cr_assert(strstr(last_error(), "stats_zscore"), "%s", last_error());
}

Test(stats_zscore_value, per_row_value)
{
    const double v[2] = {22, 50};
    const uint64_t shape[2] = {2, 1};
    const double want[2] = {0, 20 / sqrt(200)};
    tensor_t *t = make();
    tensor_t *value = tensor_from_data(v, sizeof(v), 2, shape, DT_FLOAT64);

    expect_f64(stats_zscore_value(t, 0, 1, value), 2, 2, want);
    cr_assert_null(stats_zscore_value(t, 0, 1, NULL));
    cr_assert(strstr(last_error(), "stats_zscore_value"), "%s", last_error());
    tensor_release(value);
    tensor_release(t);
}

Test(stats_mean_scale, divides_by_range)
{
    double want[10];
    tensor_t *t = make();

    for (int i = 0; i < 5; i++) {
        want[i] = (rows[i] - 22) / 99;
        want[5 + i] = (rows[5 + i] - 30) / 40;
    }
    expect_f64(stats_mean_scale(t, 1), 2, 10, want);
    cr_assert_null(stats_mean_scale(t, 4));
    tensor_release(t);
}

Test(stats_minmax_scale, between_zero_and_one)
{
    double want[10];
    tensor_t *t = make();

    for (int i = 0; i < 5; i++) {
        want[i] = (rows[i] - 1) / 99;
        want[5 + i] = (rows[5 + i] - 10) / 40;
    }
    expect_f64(stats_minmax_scale(t, -1), 2, 10, want);
    cr_assert_null(stats_minmax_scale(NULL, 0));
    cr_assert(strstr(last_error(), "stats_minmax_scale"), "%s", last_error());
    tensor_release(t);
}
