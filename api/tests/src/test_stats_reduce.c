/*
** EPITECH PROJECT, 2026
** tensor_backend
** File description:
** stats_prod, stats_mean and stats_average unit tests
*/
#include "main.h"
#include "../../src/stats/include/proto.h"
#include <criterion/criterion.h>
#include <string.h>

static const uint64_t shape23[2] = {2, 3};

static tensor_t *matrix(void)
{
    const double v[6] = {1, 2, 3, 4, 5, 6};

    return tensor_from_data(v, sizeof(v), 2, shape23, DT_FLOAT64);
}

static void expect_f64(tensor_t *t, size_t n, const double *want)
{
    const double *p;

    cr_assert_not_null(t, "%s", last_error());
    cr_assert_eq(t->dtype, DT_FLOAT64);
    cr_assert_eq(tensor_numel(t), n);
    p = tensor_const_data(t);
    for (size_t i = 0; i < n; i++)
        cr_assert_float_eq(p[i], want[i], 1e-12, "index %zu", i);
    tensor_release(t);
}

Test(stats_reduce, prod_and_mean)
{
    tensor_t *m = matrix();
    const double prod[3] = {4, 10, 18};
    const double mean[2] = {2, 5};

    expect_f64(stats_prod(m, 0, false), 3, prod);
    expect_f64(stats_mean(m, 1, false), 2, mean);
    cr_assert_null(stats_mean(NULL, 0, false));
    cr_assert_str_eq(last_error(), "stats_mean: tensor is NULL");
    tensor_release(m);
}

Test(stats_reduce, average_with_weights_of_the_same_shape)
{
    tensor_t *m = matrix();
    const double w[6] = {1, 1, 2, 0, 1, 1};
    const double want[2] = {(1 + 2 + 6) / 4.0, (0 + 5 + 6) / 2.0};
    tensor_t *weights = tensor_from_data(w, sizeof(w), 2, shape23, DT_FLOAT64);

    expect_f64(stats_average(m, weights, 1, false), 2, want);
    tensor_release(weights);
    tensor_release(m);
}

Test(stats_reduce, average_with_broadcast_weights)
{
    tensor_t *m = matrix();
    const double w[3] = {1, 0, 3};
    const double per_row[2] = {1.0, 1.0};
    const double want_row[2] = {(1 + 9) / 4.0, (4 + 18) / 4.0};
    const double col[2] = {1, 3};
    const double want_col[3] = {(1 + 12) / 4.0, (2 + 15) / 4.0, (3 + 18) / 4.0};
    const uint64_t s3[1] = {3};
    const uint64_t s21[2] = {2, 1};
    tensor_t *by_col = tensor_from_data(w, sizeof(w), 1, s3, DT_FLOAT64);
    tensor_t *by_row = tensor_from_data(col, sizeof(col), 2, s21, DT_FLOAT64);

    (void)per_row;
    expect_f64(stats_average(m, by_col, 1, false), 2, want_row);
    expect_f64(stats_average(m, by_row, 0, false), 3, want_col);
    tensor_release(by_col);
    tensor_release(by_row);
    tensor_release(m);
}

Test(stats_reduce, average_of_integers_is_a_float_and_keepdim)
{
    const int32_t v[4] = {1, 2, 3, 4};
    const int32_t w[4] = {1, 1, 1, 3};
    const uint64_t shape[2] = {2, 2};
    tensor_t *t = tensor_from_data(v, sizeof(v), 2, shape, DT_INT32);
    tensor_t *weights = tensor_from_data(w, sizeof(w), 2, shape, DT_INT32);
    tensor_t *out = stats_average(t, weights, 1, true);

    cr_assert_not_null(out, "%s", last_error());
    cr_assert_eq(out->ndim, 2);
    cr_assert_eq(out->shape[1], 1);
    cr_assert_float_eq(((const double *)tensor_const_data(out))[0], 1.5, 1e-12);
    cr_assert_float_eq(((const double *)tensor_const_data(out))[1], 15.0 / 4.0, 1e-12);
    tensor_release(out);
    tensor_release(weights);
    tensor_release(t);
}

Test(stats_reduce, average_without_weights_is_the_plain_mean)
{
    tensor_t *m = matrix();
    tensor_t *plain = stats_mean(m, 1, false);
    tensor_t *avg = stats_average(m, NULL, 1, false);

    cr_assert_not_null(avg, "%s", last_error());
    cr_assert_eq(tensor_numel(avg), tensor_numel(plain));
    cr_assert_arr_eq(tensor_const_data(avg), tensor_const_data(plain), tensor_numel(avg) * sizeof(double));
    tensor_release(avg);
    tensor_release(plain);
    tensor_release(m);
}

Test(stats_reduce, average_errors)
{
    tensor_t *m = matrix();
    const double zeros[6] = {0, 0, 0, 1, 1, 1};
    const double bad[4] = {1, 2, 3, 4};
    const uint64_t s4[1] = {4};
    tensor_t *z = tensor_from_data(zeros, sizeof(zeros), 2, shape23, DT_FLOAT64);
    tensor_t *w4 = tensor_from_data(bad, sizeof(bad), 1, s4, DT_FLOAT64);

    cr_assert_null(stats_average(m, z, 1, false));
    cr_assert_str_eq(last_error(), "stats_average: weights sum to zero");
    cr_assert_null(stats_average(m, w4, 1, false));
    cr_assert_not_null(strstr(last_error(), "incompatible"));
    cr_assert_null(stats_average(m, z, 2, false));
    cr_assert_not_null(strstr(last_error(), "stats_average: invalid axis got 2"));
    cr_assert_null(stats_average(NULL, z, 0, false));
    tensor_release(w4);
    tensor_release(z);
    tensor_release(m);
}
