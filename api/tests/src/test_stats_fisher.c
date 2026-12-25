/*
** EPITECH PROJECT, 2026
** tensor_backend
** File description:
** Fisher transform, standard errors and class centers unit tests
*/
#include "main.h"
#include "../../src/stats/include/proto.h"
#include <criterion/criterion.h>
#include <math.h>
#include <string.h>

Test(stats_fisher_z, values_and_inverse)
{
    cr_assert_float_eq(stats_fisher_z(0.0), 0.0, 1e-12);
    cr_assert_float_eq(stats_fisher_z(0.5), 0.5493061443340548, 1e-12);
    cr_assert_float_eq(stats_fisher_z(-0.5), -0.5493061443340548, 1e-12);
    cr_assert(isinf(stats_fisher_z(1.0)));
    cr_assert_float_eq(stats_fisher_z_inverse(stats_fisher_z(0.3)), 0.3, 1e-12);
    cr_assert_float_eq(stats_fisher_z_inverse(0.0), 0.0, 1e-12);
}

Test(stats_fisher_z, invalid_r)
{
    cr_assert(isnan(stats_fisher_z(1.5)));
    cr_assert(strstr(last_error(), "stats_fisher_z: invalid r got 1.5"), "%s", last_error());
    cr_assert(isnan(stats_fisher_z(NAN)));
}

Test(stats_se_mean, infinite_and_finite_population)
{
    cr_assert_float_eq(stats_se_mean(10.0, 25, 0), 2.0, 1e-12);
    cr_assert_float_eq(stats_se_mean(10.0, 25, 100), 2.0 * sqrt(75.0 / 99.0), 1e-12);
    cr_assert_float_eq(stats_se_mean(10.0, 25, 25), 0.0, 1e-12);
    cr_assert_float_eq(stats_se_mean(10.0, 1, 1), 0.0, 1e-12);
}

Test(stats_se_mean, errors)
{
    cr_assert(isnan(stats_se_mean(10.0, 0, 0)));
    cr_assert(strstr(last_error(), "stats_se_mean: n must be strictly positive"), "%s", last_error());
    cr_assert(isnan(stats_se_mean(10.0, 25, 10)));
    cr_assert(strstr(last_error(), "population got 10 must be 0 or >= n got 25"), "%s", last_error());
    cr_assert(isnan(stats_se_mean(-1.0, 25, 0)));
    cr_assert(strstr(last_error(), "invalid std"), "%s", last_error());
}

Test(stats_se_freq, infinite_and_finite_population)
{
    cr_assert_float_eq(stats_se_freq(0.5, 100, 0), 0.05, 1e-12);
    cr_assert_float_eq(stats_se_freq(0.5, 100, 1000), 0.05 * sqrt(900.0 / 999.0), 1e-12);
    cr_assert_float_eq(stats_se_freq(0.0, 100, 0), 0.0, 1e-12);
}

Test(stats_se_freq, errors_name_the_function)
{
    cr_assert(isnan(stats_se_freq(1.5, 100, 0)));
    cr_assert(strstr(last_error(), "stats_se_freq: invalid p got 1.5"), "%s", last_error());
    cr_assert(isnan(stats_se_freq(0.5, 0, 0)));
    cr_assert(strstr(last_error(), "stats_se_freq: n must be"), "%s", last_error());
    cr_assert(isnan(stats_se_freq(0.5, 100, 50)));
    cr_assert(strstr(last_error(), "stats_se_freq: population"), "%s", last_error());
}

Test(stats_class_centers, midpoints)
{
    const double edges[4] = {0, 10, 20, 40};
    const double want[3] = {5, 15, 30};
    const uint64_t shape[1] = {4};
    tensor_t *e = tensor_from_data(edges, sizeof(edges), 1, shape, DT_FLOAT64);
    tensor_t *c = stats_class_centers(e);

    cr_assert_not_null(c, "%s", last_error());
    cr_assert_eq(tensor_dtype(c), DT_FLOAT64);
    cr_assert_eq(tensor_numel(c), 3);
    cr_assert_arr_eq(tensor_const_data(c), want, sizeof(want));
    tensor_release(c);
    tensor_release(e);
}

Test(stats_class_centers, int_edges_and_errors)
{
    const int32_t one[1] = {5};
    const int32_t two[2] = {0, 3};
    const int32_t grid[4] = {0, 1, 2, 3};
    const uint64_t s1[1] = {1};
    const uint64_t s2[1] = {2};
    const uint64_t s22[2] = {2, 2};
    tensor_t *a = tensor_from_data(one, sizeof(one), 1, s1, DT_INT32);
    tensor_t *b = tensor_from_data(two, sizeof(two), 1, s2, DT_INT32);
    tensor_t *c = tensor_from_data(grid, sizeof(grid), 2, s22, DT_INT32);
    tensor_t *out = stats_class_centers(b);

    cr_assert_not_null(out, "%s", last_error());
    cr_assert_float_eq(((const double *)tensor_const_data(out))[0], 1.5, 1e-12);
    tensor_release(out);
    cr_assert_null(stats_class_centers(a));
    cr_assert(strstr(last_error(), "stats_class_centers: need at least 2 edges got 1"), "%s", last_error());
    cr_assert_null(stats_class_centers(c));
    cr_assert(strstr(last_error(), "stats_class_centers: edges must be 1D got 2D"), "%s", last_error());
    cr_assert_null(stats_class_centers(NULL));
    tensor_release(a);
    tensor_release(b);
    tensor_release(c);
}
