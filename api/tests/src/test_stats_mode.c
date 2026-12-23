/*
** EPITECH PROJECT, 2026
** tensor_backend
** File description:
** stats_mode, stats_any and stats_all unit tests
*/
#include "main.h"
#include "../../src/stats/include/proto.h"
#include <criterion/criterion.h>
#include <math.h>
#include <string.h>

static void expect_i32(tensor_t *t, size_t n, const int32_t *want)
{
    cr_assert_not_null(t, "%s", last_error());
    cr_assert_eq(t->dtype, DT_INT32);
    cr_assert_eq(tensor_numel(t), n);
    cr_assert_arr_eq(tensor_const_data(t), want, n * sizeof(*want));
    tensor_release(t);
}

static void expect_bool(tensor_t *t, size_t n, const uint8_t *want)
{
    cr_assert_not_null(t, "%s", last_error());
    cr_assert_eq(t->dtype, DT_BOOL);
    cr_assert_eq(tensor_numel(t), n);
    cr_assert_arr_eq(tensor_const_data(t), want, n);
    tensor_release(t);
}

Test(stats_mode, most_frequent_and_smallest_on_ties)
{
    const int32_t v[8] = {3, 1, 3, 2, 5, 5, 2, 2};
    const uint64_t shape[2] = {2, 4};
    const int32_t rows[2] = {3, 2};
    const int32_t cols[4] = {3, 1, 2, 2};
    tensor_t *t = tensor_from_data(v, sizeof(v), 2, shape, DT_INT32);

    expect_i32(stats_mode(t, 1, false), 2, rows);
    expect_i32(stats_mode(t, 0, false), 4, cols);
    tensor_release(t);
}

Test(stats_mode, keepdim_negative_axis_and_transposed_view)
{
    const int32_t v[6] = {1, 1, 2, 7, 7, 7};
    const uint64_t shape[2] = {2, 3};
    const int32_t want[2] = {1, 7};
    tensor_t *t = tensor_from_data(v, sizeof(v), 2, shape, DT_INT32);
    tensor_t *k = stats_mode(t, -1, true);
    tensor_t *tr = tensor_transpose(t, 0, 1);

    cr_assert_not_null(k, "%s", last_error());
    cr_assert_eq(k->ndim, 2);
    cr_assert_eq(k->shape[1], 1);
    cr_assert_arr_eq(tensor_const_data(k), want, sizeof(want));
    expect_i32(stats_mode(tr, 0, false), 2, want);
    tensor_release(tr);
    tensor_release(k);
    tensor_release(t);
}

Test(stats_mode, floats_and_nan)
{
    const double v[5] = {0.5, NAN, 0.5, NAN, NAN};
    const uint64_t shape[1] = {5};
    tensor_t *t = tensor_from_data(v, sizeof(v), 1, shape, DT_FLOAT64);
    tensor_t *m = stats_mode(t, 0, false);
    const double w[4] = {2.5, 1.5, 1.5, 2.5};
    const uint64_t s4[1] = {4};
    tensor_t *u = tensor_from_data(w, sizeof(w), 1, s4, DT_FLOAT64);
    tensor_t *n = stats_mode(u, 0, false);

    cr_assert_not_null(m, "%s", last_error());
    cr_assert(isnan(*(const double *)tensor_const_data(m)));
    cr_assert_not_null(n, "%s", last_error());
    cr_assert_float_eq(*(const double *)tensor_const_data(n), 1.5, 1e-12);
    tensor_release(n);
    tensor_release(u);
    tensor_release(m);
    tensor_release(t);
}

Test(stats_mode, errors)
{
    const uint64_t shape[2] = {2, 0};
    tensor_t *t = tensor_empty(2, shape, DT_INT32);

    cr_assert_null(stats_mode(t, 1, false));
    cr_assert_str_eq(last_error(), "stats_mode: axis 1 is empty");
    cr_assert_null(stats_mode(t, 2, false));
    cr_assert_not_null(strstr(last_error(), "stats_mode: axis 2"));
    cr_assert_null(stats_mode(NULL, 0, false));
    cr_assert_str_eq(last_error(), "stats_mode: tensor is NULL");
    tensor_release(t);
}

Test(stats_mode, empty_tensor_with_a_non_empty_axis)
{
    const uint64_t shape[2] = {0, 3};
    tensor_t *e = tensor_empty(2, shape, DT_INT32);
    tensor_t *out = stats_mode(e, 1, false);

    cr_assert_not_null(out, "%s", last_error());
    cr_assert_eq(tensor_numel(out), 0);
    cr_assert_eq(out->ndim, 1);
    cr_assert_eq(out->dtype, DT_INT32);
    tensor_release(out);
    tensor_release(e);
}

Test(stats_any_all, rows_and_columns)
{
    const double v[6] = {0, 0, 0.5, 1, 2, 3};
    const uint64_t shape[2] = {2, 3};
    const uint8_t any_rows[2] = {1, 1};
    const uint8_t all_rows[2] = {0, 1};
    const uint8_t any_cols[3] = {1, 1, 1};
    const uint8_t all_cols[3] = {0, 0, 1};
    tensor_t *t = tensor_from_data(v, sizeof(v), 2, shape, DT_FLOAT64);

    expect_bool(stats_any(t, 1, false), 2, any_rows);
    expect_bool(stats_all(t, 1, false), 2, all_rows);
    expect_bool(stats_any(t, 0, false), 3, any_cols);
    expect_bool(stats_all(t, 0, false), 3, all_cols);
    tensor_release(t);
}

Test(stats_any_all, empty_axis_nan_and_errors)
{
    const uint64_t shape[2] = {0, 2};
    const uint8_t any_empty[2] = {0, 0};
    const uint8_t all_empty[2] = {1, 1};
    const double v[2] = {NAN, 0};
    const uint64_t s2[1] = {2};
    const uint8_t nan_any[1] = {1};
    const uint8_t nan_all[1] = {0};
    tensor_t *e = tensor_empty(2, shape, DT_INT32);
    tensor_t *n = tensor_from_data(v, sizeof(v), 1, s2, DT_FLOAT64);

    expect_bool(stats_any(e, 0, false), 2, any_empty);
    expect_bool(stats_all(e, 0, false), 2, all_empty);
    expect_bool(stats_any(n, 0, false), 1, nan_any);
    expect_bool(stats_all(n, 0, false), 1, nan_all);
    cr_assert_null(stats_all(n, 3, false));
    cr_assert_not_null(strstr(last_error(), "stats_all: axis 3"));
    cr_assert_null(stats_any(NULL, 0, false));
    cr_assert_str_eq(last_error(), "stats_any: tensor is NULL");
    tensor_release(n);
    tensor_release(e);
}
