/*
** EPITECH PROJECT, 2026
** tensor_backend
** File description:
** stats_iqr, stats_outlier_bounds and stats_robust_scale unit tests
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

Test(stats_iqr, third_quartile_minus_first)
{
    const double want[2] = {2, 20};
    const double columns[5] = {4.5, 9, 13.5, 18, 25};
    tensor_t *t = make();
    tensor_t *k = stats_iqr(t, 1, true, INTERP_LINEAR);

    expect_f64(stats_iqr(t, 1, false, INTERP_LINEAR), 2, want);
    cr_assert_not_null(k, "%s", last_error());
    cr_assert_eq(tensor_ndim(k), 2);
    cr_assert_eq(k->shape[1], 1);
    tensor_release(k);
    expect_f64(stats_iqr(t, 0, false, INTERP_LINEAR), 5, columns);
    tensor_release(t);
}

Test(stats_iqr, method_changes_the_quartiles)
{
    const double v[4] = {1, 2, 3, 4};
    const uint64_t shape[1] = {4};
    const double linear[1] = {1.5};
    const double lower[1] = {2};
    const double nearest[1] = {1};
    tensor_t *t = tensor_from_data(v, sizeof(v), 1, shape, DT_FLOAT64);

    expect_f64(stats_iqr(t, 0, false, INTERP_LINEAR), 1, linear);
    expect_f64(stats_iqr(t, 0, false, INTERP_LOWER), 1, lower);
    expect_f64(stats_iqr(t, 0, false, INTERP_HIGHER), 1, lower);
    expect_f64(stats_iqr(t, 0, false, INTERP_MIDPOINT), 1, lower);
    expect_f64(stats_iqr(t, 0, false, INTERP_NEAREST), 1, nearest);
    tensor_release(t);
}

Test(stats_iqr, error_names_the_function)
{
    cr_assert_null(stats_iqr(NULL, 0, false, INTERP_LINEAR));
    cr_assert_str_eq(last_error(), "stats_iqr: tensor is NULL");
}

Test(stats_outlier_bounds, tukey_fences)
{
    const double low[2] = {-1, -10};
    const double high[2] = {7, 70};
    tensor_t *t = make();
    tensor_t *lower = NULL;
    tensor_t *upper = NULL;

    cr_assert(stats_outlier_bounds(t, 1.5, 1, &lower, &upper), "%s", last_error());
    cr_assert_eq(tensor_ndim(lower), 2);
    cr_assert_eq(lower->shape[1], 1);
    expect_f64(lower, 2, low);
    expect_f64(upper, 2, high);
    tensor_release(t);
}

Test(stats_outlier_bounds, factor_zero_gives_the_quartiles)
{
    const double low[2] = {2, 20};
    const double high[2] = {4, 40};
    tensor_t *t = make();
    tensor_t *lower = NULL;
    tensor_t *upper = NULL;

    cr_assert(stats_outlier_bounds(t, 0.0, -1, &lower, &upper), "%s", last_error());
    expect_f64(lower, 2, low);
    expect_f64(upper, 2, high);
    tensor_release(t);
}

Test(stats_outlier_bounds, failures_leave_both_outputs_null)
{
    tensor_t *t = make();
    tensor_t *lower = (tensor_t *)0x1;
    tensor_t *upper = (tensor_t *)0x1;

    cr_assert_not(stats_outlier_bounds(t, 1.5, 9, &lower, &upper));
    cr_assert_null(lower);
    cr_assert_null(upper);
    cr_assert_str_eq(last_error(), "stats_outlier_bounds: invalid axis got 9 must be between [-2, 2[");
    cr_assert_not(stats_outlier_bounds(t, -1.0, 1, &lower, &upper));
    cr_assert_str_eq(last_error(), "stats_outlier_bounds: invalid tukey_factor got -1.000000 must be >= 0");
    cr_assert_not(stats_outlier_bounds(t, 1.5, 1, NULL, &upper));
    cr_assert_str_eq(last_error(), "stats_outlier_bounds: output pointer is NULL");
    cr_assert_not(stats_outlier_bounds(NULL, 1.5, 1, &lower, &upper));
    cr_assert_str_eq(last_error(), "stats_outlier_bounds: tensor is NULL");
    tensor_release(t);
}

Test(stats_robust_scale, subtracts_the_median_and_divides_by_the_iqr)
{
    const double want[10] = {-1, -0.5, 0, 0.5, 48.5, -1, -0.5, 0, 0.5, 1};
    tensor_t *t = make();
    tensor_t *r = stats_robust_scale(t, 1);

    cr_assert_not_null(r, "%s", last_error());
    cr_assert_eq(tensor_ndim(r), 2);
    cr_assert_eq(r->shape[0], 2);
    cr_assert_eq(r->shape[1], 5);
    expect_f64(r, 10, want);
    tensor_release(t);
}

Test(stats_robust_scale, along_the_first_axis)
{
    const double want[10] = {-1, -1, -1, -1, 1, 1, 1, 1, 1, -1};
    tensor_t *t = make();

    expect_f64(stats_robust_scale(t, 0), 10, want);
    tensor_release(t);
}

Test(stats_robust_scale, errors)
{
    tensor_t *t = make();

    cr_assert_null(stats_robust_scale(t, 5));
    cr_assert_str_eq(last_error(), "stats_robust_scale: invalid axis got 5 must be between [-2, 2[");
    cr_assert_null(stats_robust_scale(NULL, 0));
    cr_assert_str_eq(last_error(), "stats_robust_scale: tensor is NULL");
    tensor_release(t);
}
