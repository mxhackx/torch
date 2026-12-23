/*
** EPITECH PROJECT, 2026
** tensor_backend
** File description:
** stats_sort and stats_argsort unit tests
*/
#include "main.h"
#include "../../src/stats/include/proto.h"
#include <criterion/criterion.h>
#include <math.h>
#include <string.h>

static const uint64_t shape23[2] = {2, 3};

static void expect_i32(tensor_t *t, size_t n, const int32_t *want)
{
    cr_assert_not_null(t, "%s", last_error());
    cr_assert_eq(t->dtype, DT_INT32);
    cr_assert_eq(tensor_numel(t), n);
    cr_assert_arr_eq(tensor_const_data(t), want, n * sizeof(*want));
    tensor_release(t);
}

static void expect_i64(tensor_t *t, size_t n, const int64_t *want)
{
    cr_assert_not_null(t, "%s", last_error());
    cr_assert_eq(t->dtype, DT_INT64);
    cr_assert_eq(tensor_numel(t), n);
    cr_assert_arr_eq(tensor_const_data(t), want, n * sizeof(*want));
    tensor_release(t);
}

Test(stats_sort, rows_columns_and_descending)
{
    const int32_t v[6] = {3, 1, 2, 9, 7, 8};
    const int32_t rows[6] = {1, 2, 3, 7, 8, 9};
    const int32_t rows_desc[6] = {3, 2, 1, 9, 8, 7};
    const int32_t cols[6] = {3, 1, 2, 9, 7, 8};
    const int32_t cols_desc[6] = {9, 7, 8, 3, 1, 2};
    tensor_t *t = tensor_from_data(v, sizeof(v), 2, shape23, DT_INT32);

    expect_i32(stats_sort(t, 1, false), 6, rows);
    expect_i32(stats_sort(t, -1, true), 6, rows_desc);
    expect_i32(stats_sort(t, 0, false), 6, cols);
    expect_i32(stats_sort(t, 0, true), 6, cols_desc);
    tensor_release(t);
}

Test(stats_sort, middle_axis_of_three_dims_keeps_the_layout)
{
    const int32_t v[12] = {5, 6, 1, 2, 3, 4,   9, 0, 8, 7, 7, 1};
    const uint64_t shape[3] = {2, 3, 2};
    const int32_t want[12] = {1, 2, 3, 4, 5, 6,   7, 0, 8, 1, 9, 7};
    tensor_t *t = tensor_from_data(v, sizeof(v), 3, shape, DT_INT32);

    expect_i32(stats_sort(t, 1, false), 12, want);
    tensor_release(t);
}

Test(stats_sort, transposed_view_and_input_untouched)
{
    const int32_t v[6] = {3, 1, 2, 9, 7, 8};
    const int32_t sorted_cols[6] = {1, 7, 2, 8, 3, 9};
    tensor_t *t = tensor_from_data(v, sizeof(v), 2, shape23, DT_INT32);
    tensor_t *tr = tensor_transpose(t, 0, 1);

    expect_i32(stats_sort(tr, 0, false), 6, sorted_cols);
    cr_assert_arr_eq(tensor_const_data(t), v, sizeof(v));
    tensor_release(tr);
    tensor_release(t);
}

Test(stats_sort, int64_beyond_double_precision_and_floats_with_nan)
{
    const int64_t big[3] = {(1LL << 62) + 1, (1LL << 62), -5};
    const int64_t want_big[3] = {-5, 1LL << 62, (1LL << 62) + 1};
    const uint64_t s3[1] = {3};
    const double f[4] = {2.0, NAN, -1.0, 0.5};
    const uint64_t s4[1] = {4};
    tensor_t *b = tensor_from_data(big, sizeof(big), 1, s3, DT_INT64);
    tensor_t *x = tensor_from_data(f, sizeof(f), 1, s4, DT_FLOAT64);
    tensor_t *asc = stats_sort(x, 0, false);
    tensor_t *desc = stats_sort(x, 0, true);
    const double *p;

    expect_i64(stats_sort(b, 0, false), 3, want_big);
    cr_assert_not_null(asc, "%s", last_error());
    p = tensor_const_data(asc);
    cr_assert_float_eq(p[0], -1.0, 1e-12);
    cr_assert_float_eq(p[2], 2.0, 1e-12);
    cr_assert(isnan(p[3]));
    p = tensor_const_data(desc);
    cr_assert(isnan(p[0]));
    cr_assert_float_eq(p[1], 2.0, 1e-12);
    cr_assert_float_eq(p[3], -1.0, 1e-12);
    tensor_release(desc);
    tensor_release(asc);
    tensor_release(x);
    tensor_release(b);
}

Test(stats_argsort, stable_in_both_directions)
{
    const int32_t v[5] = {2, 1, 2, 1, 3};
    const uint64_t shape[1] = {5};
    const int64_t asc[5] = {1, 3, 0, 2, 4};
    const int64_t desc[5] = {4, 0, 2, 1, 3};
    tensor_t *t = tensor_from_data(v, sizeof(v), 1, shape, DT_INT32);

    expect_i64(stats_argsort(t, 0, false), 5, asc);
    expect_i64(stats_argsort(t, 0, true), 5, desc);
    tensor_release(t);
}

Test(stats_argsort, matrix_axis_and_nan_position)
{
    const double v[6] = {0.5, NAN, -1.0, 4.0, 2.0, 3.0};
    const int64_t rows[6] = {2, 0, 1, 1, 2, 0};
    const int64_t rows_desc[6] = {1, 0, 2, 0, 2, 1};
    tensor_t *t = tensor_from_data(v, sizeof(v), 2, shape23, DT_FLOAT64);

    expect_i64(stats_argsort(t, 1, false), 6, rows);
    expect_i64(stats_argsort(t, 1, true), 6, rows_desc);
    tensor_release(t);
}

Test(stats_sort, empty_tensor_and_errors)
{
    const uint64_t shape[2] = {2, 0};
    tensor_t *e = tensor_empty(2, shape, DT_INT32);
    tensor_t *out = stats_sort(e, 1, false);
    tensor_t *idx = stats_argsort(e, 0, false);

    cr_assert_not_null(out, "%s", last_error());
    cr_assert_eq(tensor_numel(out), 0);
    cr_assert_eq(out->dtype, DT_INT32);
    cr_assert_not_null(idx, "%s", last_error());
    cr_assert_eq(idx->dtype, DT_INT64);
    cr_assert_null(stats_sort(e, 2, false));
    cr_assert_not_null(strstr(last_error(), "stats_sort: axis 2"));
    cr_assert_null(stats_argsort(NULL, 0, false));
    cr_assert_str_eq(last_error(), "stats_argsort: tensor is NULL");
    tensor_release(idx);
    tensor_release(out);
    tensor_release(e);
}
