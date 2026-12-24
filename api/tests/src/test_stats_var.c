/*
** EPITECH PROJECT, 2026
** tensor_backend
** File description:
** stats_var, stats_std and stats_squared_deviation unit tests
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

Test(stats_var, population_and_sample)
{
    const double pop[2] = {1522, 200};
    const double sample[2] = {1902.5, 250};
    tensor_t *t = make();

    expect_f64(stats_var(NULL, t, 0, 1, false), 1, 2, pop);
    expect_f64(stats_var(NULL, t, 1, -1, false), 1, 2, sample);
    tensor_release(t);
}

Test(stats_var, axis_zero_and_keepdim)
{
    const double col[5] = {20.25, 81, 182.25, 324, 625};
    const double keep[2] = {1522, 200};
    tensor_t *t = make();

    expect_f64(stats_var("mine", t, 0, 0, false), 1, 5, col);
    expect_f64(stats_var(NULL, t, 0, 1, true), 2, 2, keep);
    tensor_release(t);
}

Test(stats_var, int_input)
{
    const int32_t data[4] = {1, 2, 3, 4};
    const uint64_t shape[1] = {4};
    const double want[1] = {1.5};
    tensor_t *t = tensor_from_data(data, sizeof(data), 1, shape, DT_INT32);

    cr_assert_not_null(t, "%s", last_error());
    cr_assert_null(stats_var(NULL, t, 0, 0, false));
    cr_assert(strstr(last_error(), "stats_mean"), "%s", last_error());
    expect_f64(stats_squared_deviation(NULL, t, 0, CENTER_CUSTOM_VALUE, 2.0, 0, false), 0, 1, want);
    tensor_release(t);
}

Test(stats_std, population_and_sample)
{
    const double pop[2] = {sqrt(1522), sqrt(200)};
    const double sample[2] = {sqrt(1902.5), sqrt(250)};
    tensor_t *t = make();

    expect_f64(stats_std(t, 0, 1, false), 1, 2, pop);
    expect_f64(stats_std(t, 1, 1, false), 1, 2, sample);
    tensor_release(t);
}

Test(stats_squared_deviation, around_each_center)
{
    const double mean[2] = {1522, 200};
    const double median[2] = {1883, 200};
    const double value[2] = {2006, 1100};
    tensor_t *t = make();

    expect_f64(stats_squared_deviation(NULL, t, 0, CENTER_MEAN, 0, 1, false), 1, 2, mean);
    expect_f64(stats_squared_deviation(NULL, t, 0, CENTER_MEDIAN, 0, 1, false), 1, 2, median);
    expect_f64(stats_squared_deviation(NULL, t, 0, CENTER_CUSTOM_VALUE, 0, 1, false), 1, 2, value);
    tensor_release(t);
}

Test(stats_var, errors_name_the_caller)
{
    tensor_t *t = make();

    cr_assert_null(stats_var(NULL, t, 5, 1, false));
    cr_assert(strstr(last_error(), "stats_var: invalid ddof got 5 must be < 5"), "%s", last_error());
    cr_assert_null(stats_var("mine", t, 0, 2, false));
    cr_assert(strstr(last_error(), "mine: invalid axis"), "%s", last_error());
    cr_assert_null(stats_std(t, 9, 1, false));
    cr_assert(strstr(last_error(), "stats_std: invalid ddof"), "%s", last_error());
    cr_assert_null(stats_squared_deviation(NULL, t, 0, (center_t)99, 0, 1, false));
    cr_assert(strstr(last_error(), "stats_squared_deviation: invalid center"), "%s", last_error());
    cr_assert_null(stats_var(NULL, NULL, 0, 0, false));
    tensor_release(t);
}
