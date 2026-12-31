/*
** EPITECH PROJECT, 2026
** tensor_backend
** File description:
** random_uniform, random_normal and random_cauchy unit tests
*/
#include "main.h"
#include "../../src/random/include/proto.h"
#include <criterion/criterion.h>
#include <math.h>

static double read_at(const tensor_t *t, int64_t i)
{
    int64_t idx[1] = {i};
    union { float f; double d; } v = {0};

    cr_assert(tensor_get(t, idx, 1, &v), "%s", last_error());
    return tensor_dtype(t) == DT_FLOAT32 ? (double)v.f : v.d;
}

static void stats(const tensor_t *t, double *mean, double *std)
{
    uint64_t n = tensor_numel(t);
    double sum = 0;
    double sq = 0;

    for (uint64_t i = 0; i < n; i++)
        sum += read_at(t, (int64_t)i);
    *mean = sum / (double)n;
    for (uint64_t i = 0; i < n; i++){
        double d = read_at(t, (int64_t)i) - *mean;

        sq += d * d;
    }
    *std = sqrt(sq / (double)n);
}

Test(random_uniform, values_in_range_with_expected_moments)
{
    uint64_t shape[1] = {20000};
    tensor_t *t;
    double mean;
    double std;

    random_seed(1);
    t = random_uniform(1, shape, DT_FLOAT64, 2.0, 6.0);
    cr_assert_not_null(t, "%s", last_error());
    for (int64_t i = 0; i < 20000; i++){
        double v = read_at(t, i);

        cr_assert(v >= 2.0 && v <= 6.0);
    }
    stats(t, &mean, &std);
    cr_assert_float_eq(mean, 4.0, 0.05);
    cr_assert_float_eq(std, 4.0 / sqrt(12.0), 0.05);
    tensor_release(t);
}

Test(random_uniform, float32_and_negative_bounds)
{
    uint64_t shape[1] = {1000};
    tensor_t *t;

    random_seed(2);
    t = random_uniform(1, shape, DT_FLOAT32, -3.0, -1.0);
    cr_assert_not_null(t, "%s", last_error());
    cr_assert_eq(tensor_dtype(t), DT_FLOAT32);
    for (int64_t i = 0; i < 1000; i++){
        double v = read_at(t, i);

        cr_assert(v >= -3.0 && v <= -1.0);
    }
    tensor_release(t);
}

Test(random_uniform, errors)
{
    uint64_t shape[1] = {4};

    clear_error();
    cr_assert_null(random_uniform(1, shape, DT_FLOAT64, 3.0, 3.0));
    cr_assert_not_null(strstr(last_error(), "random_uniform: need finite bounds"));
    cr_assert_null(random_uniform(1, shape, DT_FLOAT64, NAN, 1.0));
    cr_assert_null(random_uniform(1, shape, DT_FLOAT64, 0.0, INFINITY));
    cr_assert_null(random_uniform(1, shape, DT_FLOAT64, -1.7e308, 1.7e308));
    clear_error();
    cr_assert_null(random_uniform(1, shape, DT_INT32, 0.0, 1.0));
    cr_assert_str_eq(last_error(), "random_uniform: dtype int32 is not a float type");
    cr_assert_null(random_uniform(1, NULL, DT_FLOAT64, 0.0, 1.0));
}

Test(random_normal, mean_and_std)
{
    uint64_t shape[1] = {20000};
    tensor_t *t;
    double mean;
    double std;

    random_seed(3);
    t = random_normal(1, shape, DT_FLOAT64, 10.0, 2.0);
    cr_assert_not_null(t, "%s", last_error());
    stats(t, &mean, &std);
    cr_assert_float_eq(mean, 10.0, 0.1);
    cr_assert_float_eq(std, 2.0, 0.1);
    tensor_release(t);
}

Test(random_normal, float32_and_zero_std)
{
    uint64_t shape[1] = {50};
    tensor_t *t;

    random_seed(4);
    t = random_normal(1, shape, DT_FLOAT32, 5.0, 0.0);
    cr_assert_not_null(t, "%s", last_error());
    for (int64_t i = 0; i < 50; i++)
        cr_assert_float_eq(read_at(t, i), 5.0, 1e-6);
    tensor_release(t);
}

Test(random_normal, same_seed_same_tensor)
{
    uint64_t shape[1] = {9};
    tensor_t *a;
    tensor_t *b;

    random_seed(5);
    a = random_normal(1, shape, DT_FLOAT64, 0.0, 1.0);
    random_seed(5);
    b = random_normal(1, shape, DT_FLOAT64, 0.0, 1.0);
    cr_assert(tensor_equal_exact(a, b));
    tensor_release(a);
    tensor_release(b);
}

Test(random_normal, errors)
{
    uint64_t shape[1] = {4};

    clear_error();
    cr_assert_null(random_normal(1, shape, DT_FLOAT64, 0.0, -1.0));
    cr_assert_not_null(strstr(last_error(), "random_normal: need a finite mean"));
    cr_assert_null(random_normal(1, shape, DT_FLOAT64, NAN, 1.0));
    cr_assert_null(random_normal(1, shape, DT_FLOAT64, 0.0, INFINITY));
    clear_error();
    cr_assert_null(random_normal(1, shape, DT_INT32, 0.0, 1.0));
    cr_assert_str_eq(last_error(), "random_randn: dtype int32 is not a float type");
}

Test(random_cauchy, median_and_quartiles)
{
    uint64_t shape[1] = {20001};
    tensor_t *t;
    int below = 0;
    int within = 0;

    random_seed(6);
    t = random_cauchy(1, shape, DT_FLOAT64, 3.0, 2.0);
    cr_assert_not_null(t, "%s", last_error());
    for (int64_t i = 0; i < 20001; i++){
        double v = read_at(t, i);

        cr_assert(isfinite(v));
        below += v < 3.0;
        within += fabs(v - 3.0) < 2.0;
    }
    cr_assert_float_eq(below / 20001.0, 0.5, 0.02);
    cr_assert_float_eq(within / 20001.0, 0.5, 0.02);
    tensor_release(t);
}

Test(random_cauchy, errors)
{
    uint64_t shape[1] = {4};

    clear_error();
    cr_assert_null(random_cauchy(1, shape, DT_FLOAT64, 0.0, 0.0));
    cr_assert_not_null(strstr(last_error(), "random_cauchy: need a finite x0"));
    cr_assert_null(random_cauchy(1, shape, DT_FLOAT64, NAN, 1.0));
    cr_assert_null(random_cauchy(1, shape, DT_FLOAT64, 0.0, -1.0));
    clear_error();
    cr_assert_null(random_cauchy(1, shape, DT_BOOL, 0.0, 1.0));
    cr_assert_str_eq(last_error(), "random_cauchy: dtype bool is not a float type");
}
