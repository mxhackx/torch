/*
** EPITECH PROJECT, 2026
** tensor_backend
** File description:
** stats_mean_absolute_deviation and stats_median_absolute_deviation unit tests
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

Test(stats_mean_absolute_deviation, around_each_center)
{
    const double median[2] = {20.2, 12};
    const double mean[2] = {31.2, 12};
    const double mode[2] = {21, 20};
    const double value[2] = {22, 30};
    tensor_t *t = make();

    expect_f64(stats_mean_absolute_deviation(t, CENTER_MEDIAN, 0, 1, false), 1, 2, median);
    expect_f64(stats_mean_absolute_deviation(t, CENTER_MEAN, 0, 1, false), 1, 2, mean);
    expect_f64(stats_mean_absolute_deviation(t, CENTER_MODE, 0, 1, false), 1, 2, mode);
    expect_f64(stats_mean_absolute_deviation(t, CENTER_CUSTOM_VALUE, 0, 1, false), 1, 2, value);
    tensor_release(t);
}

Test(stats_mean_absolute_deviation, axis_keepdim_and_custom_value)
{
    const double columns[5] = {4.5, 9, 13.5, 18, 25};
    const double keep[2] = {20.2, 12};
    tensor_t *t = make();
    tensor_t *k = stats_mean_absolute_deviation(t, CENTER_MEDIAN, 0, -1, true);

    cr_assert_not_null(k, "%s", last_error());
    cr_assert_eq(tensor_ndim(k), 2);
    cr_assert_eq(k->shape[1], 1);
    cr_assert_float_eq(((const double *)tensor_const_data(k))[0], keep[0], 1e-9);
    tensor_release(k);
    expect_f64(stats_mean_absolute_deviation(t, CENTER_MEDIAN, 0, 0, false), 1, 5, columns);
    tensor_release(t);
}

Test(stats_median_absolute_deviation, around_each_center)
{
    const double median[2] = {1, 10};
    const double mean[2] = {20, 10};
    const double mode[2] = {2, 20};
    const double value[2] = {3, 30};
    tensor_t *t = make();

    expect_f64(stats_median_absolute_deviation(t, CENTER_MEDIAN, 0, 1, false), 1, 2, median);
    expect_f64(stats_median_absolute_deviation(t, CENTER_MEAN, 0, 1, false), 1, 2, mean);
    expect_f64(stats_median_absolute_deviation(t, CENTER_MODE, 0, 1, false), 1, 2, mode);
    expect_f64(stats_median_absolute_deviation(t, CENTER_CUSTOM_VALUE, 0, 1, false), 1, 2, value);
    tensor_release(t);
}

Test(stats_median_absolute_deviation, keepdim_and_integer_input)
{
    const int32_t v[5] = {1, 2, 3, 4, 100};
    const uint64_t shape[1] = {5};
    tensor_t *t = make();
    tensor_t *k = stats_median_absolute_deviation(t, CENTER_MEDIAN, 0, -1, true);
    tensor_t *i = tensor_from_data(v, sizeof(v), 1, shape, DT_INT32);
    tensor_t *r = stats_median_absolute_deviation(i, CENTER_MEDIAN, 0, 0, false);

    cr_assert_not_null(k, "%s", last_error());
    cr_assert_eq(tensor_ndim(k), 2);
    cr_assert_eq(k->shape[1], 1);
    cr_assert_not_null(r, "%s", last_error());
    cr_assert_float_eq(*(const float *)tensor_const_data(r), 1.0f, 1e-6);
    tensor_release(r);
    tensor_release(i);
    tensor_release(k);
    tensor_release(t);
}

Test(stats_mean_absolute_deviation, error_messages)
{
    const uint64_t zero[1] = {0};
    tensor_t *t = make();
    tensor_t *empty = tensor_new(1, zero, DT_FLOAT64);

    cr_assert_null(stats_mean_absolute_deviation(NULL, CENTER_MEAN, 0, 0, false));
    cr_assert_str_eq(last_error(), "stats_mean_absolute_deviation: tensor is NULL");
    cr_assert_null(stats_mean_absolute_deviation(t, CENTER_COUNT, 0, 1, false));
    cr_assert_str_eq(last_error(), "stats_mean_absolute_deviation: invalid center");
    cr_assert_null(stats_mean_absolute_deviation(t, CENTER_MEAN, 0, 2, false));
    cr_assert_str_eq(last_error(), "stats_mean_absolute_deviation: invalid axis got 2 must be between [-2, 2[");
    cr_assert_not_null(empty, "%s", last_error());
    cr_assert_null(stats_mean_absolute_deviation(empty, CENTER_MEAN, 0, 0, false));
    cr_assert_str_eq(last_error(), "stats_mean_absolute_deviation: tensor is empty");
    tensor_release(empty);
    tensor_release(t);
}

Test(stats_median_absolute_deviation, error_messages)
{
    tensor_t *t = make();

    cr_assert_null(stats_median_absolute_deviation(NULL, CENTER_MEAN, 0, 0, false));
    cr_assert_str_eq(last_error(), "stats_median_absolute_deviation: tensor is NULL");
    cr_assert_null(stats_median_absolute_deviation(t, (center_t)-1, 0, 1, false));
    cr_assert_str_eq(last_error(), "stats_median_absolute_deviation: invalid center");
    cr_assert_null(stats_median_absolute_deviation(t, CENTER_MEAN, 0, -3, false));
    cr_assert_str_eq(last_error(), "stats_median_absolute_deviation: invalid axis got -3 must be between [-2, 2[");
    tensor_release(t);
}
