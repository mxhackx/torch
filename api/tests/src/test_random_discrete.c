/*
** EPITECH PROJECT, 2026
** tensor_backend
** File description:
** random_bernoulli, random_binomial and random_poisson unit tests
*/
#include "main.h"
#include "../../src/random/include/proto.h"
#include <criterion/criterion.h>
#include <math.h>

static int64_t read_at(const tensor_t *t, int64_t i)
{
    int64_t idx[1] = {i};
    int64_t v = 0;

    cr_assert(tensor_get(t, idx, 1, &v), "%s", last_error());
    return v;
}

static void stats(const tensor_t *t, double *mean, double *var)
{
    uint64_t n = tensor_numel(t);
    double sum = 0;
    double sq = 0;

    for (uint64_t i = 0; i < n; i++)
        sum += (double)read_at(t, (int64_t)i);
    *mean = sum / (double)n;
    for (uint64_t i = 0; i < n; i++){
        double d = (double)read_at(t, (int64_t)i) - *mean;

        sq += d * d;
    }
    *var = sq / (double)n;
}

Test(random_bernoulli, frequency_matches_p)
{
    uint64_t shape[1] = {20000};
    tensor_t *t;
    double mean;
    double var;

    random_seed(1);
    t = random_bernoulli(1, shape, 0.3);
    cr_assert_not_null(t, "%s", last_error());
    cr_assert_eq(tensor_dtype(t), DT_INT64);
    for (int64_t i = 0; i < 20000; i++)
        cr_assert(read_at(t, i) == 0 || read_at(t, i) == 1);
    stats(t, &mean, &var);
    cr_assert_float_eq(mean, 0.3, 0.02);
    tensor_release(t);
}

Test(random_bernoulli, extreme_probabilities)
{
    uint64_t shape[1] = {100};
    tensor_t *zero = random_bernoulli(1, shape, 0.0);
    tensor_t *one = random_bernoulli(1, shape, 1.0);

    cr_assert_not_null(zero);
    cr_assert_not_null(one);
    for (int64_t i = 0; i < 100; i++){
        cr_assert_eq(read_at(zero, i), 0);
        cr_assert_eq(read_at(one, i), 1);
    }
    tensor_release(zero);
    tensor_release(one);
}

Test(random_bernoulli, errors)
{
    uint64_t shape[1] = {4};

    clear_error();
    cr_assert_null(random_bernoulli(1, shape, 1.5));
    cr_assert_str_eq(last_error(), "random_bernoulli: p (1.5) must be between 0 and 1");
    cr_assert_null(random_bernoulli(1, shape, -0.1));
    cr_assert_null(random_bernoulli(1, shape, NAN));
    cr_assert_null(random_bernoulli(1, NULL, 0.5));
}

Test(random_binomial, mean_and_variance)
{
    uint64_t shape[1] = {20000};
    tensor_t *t;
    double mean;
    double var;

    random_seed(2);
    t = random_binomial(1, shape, 40, 0.25);
    cr_assert_not_null(t, "%s", last_error());
    for (int64_t i = 0; i < 20000; i++)
        cr_assert(read_at(t, i) >= 0 && read_at(t, i) <= 40);
    stats(t, &mean, &var);
    cr_assert_float_eq(mean, 10.0, 0.15);
    cr_assert_float_eq(var, 7.5, 0.4);
    tensor_release(t);
}

Test(random_binomial, large_p_uses_the_symmetry)
{
    uint64_t shape[1] = {20000};
    tensor_t *t;
    double mean;
    double var;

    random_seed(3);
    t = random_binomial(1, shape, 100, 0.9);
    cr_assert_not_null(t, "%s", last_error());
    stats(t, &mean, &var);
    cr_assert_float_eq(mean, 90.0, 0.3);
    cr_assert_float_eq(var, 9.0, 0.6);
    tensor_release(t);
}

Test(random_binomial, degenerate_cases)
{
    uint64_t shape[1] = {50};
    tensor_t *none = random_binomial(1, shape, 0, 0.5);
    tensor_t *never = random_binomial(1, shape, 10, 0.0);
    tensor_t *always = random_binomial(1, shape, 10, 1.0);

    for (int64_t i = 0; i < 50; i++){
        cr_assert_eq(read_at(none, i), 0);
        cr_assert_eq(read_at(never, i), 0);
        cr_assert_eq(read_at(always, i), 10);
    }
    tensor_release(none);
    tensor_release(never);
    tensor_release(always);
}

Test(random_binomial, huge_n_is_fast_when_p_is_tiny)
{
    uint64_t shape[1] = {100};
    tensor_t *t = random_binomial(1, shape, 1LL << 50, 1e-14);

    cr_assert_not_null(t, "%s", last_error());
    for (int64_t i = 0; i < 100; i++)
        cr_assert(read_at(t, i) >= 0 && read_at(t, i) < 100);
    tensor_release(t);
}

Test(random_binomial, errors)
{
    uint64_t shape[1] = {4};

    clear_error();
    cr_assert_null(random_binomial(1, shape, -1, 0.5));
    cr_assert_not_null(strstr(last_error(), "random_binomial: n (-1)"));
    cr_assert_null(random_binomial(1, shape, (1LL << 53) + 1, 0.5));
    clear_error();
    cr_assert_null(random_binomial(1, shape, 5, 2.0));
    cr_assert_str_eq(last_error(), "random_binomial: p (2) must be between 0 and 1");
    cr_assert_null(random_binomial(1, shape, 5, NAN));
}

Test(random_poisson, small_lambda_mean_and_variance)
{
    uint64_t shape[1] = {20000};
    tensor_t *t;
    double mean;
    double var;

    random_seed(4);
    t = random_poisson(1, shape, 4.0);
    cr_assert_not_null(t, "%s", last_error());
    stats(t, &mean, &var);
    cr_assert_float_eq(mean, 4.0, 0.1);
    cr_assert_float_eq(var, 4.0, 0.2);
    tensor_release(t);
}

Test(random_poisson, large_lambda_mean_and_variance)
{
    uint64_t shape[1] = {5000};
    tensor_t *t;
    double mean;
    double var;

    random_seed(5);
    t = random_poisson(1, shape, 200.0);
    cr_assert_not_null(t, "%s", last_error());
    stats(t, &mean, &var);
    cr_assert_float_eq(mean, 200.0, 1.5);
    cr_assert_float_eq(var, 200.0, 20.0);
    tensor_release(t);
}

Test(random_poisson, zero_lambda_gives_zeros)
{
    uint64_t shape[1] = {30};
    tensor_t *t = random_poisson(1, shape, 0.0);

    cr_assert_not_null(t, "%s", last_error());
    for (int64_t i = 0; i < 30; i++)
        cr_assert_eq(read_at(t, i), 0);
    tensor_release(t);
}

Test(random_poisson, errors)
{
    uint64_t shape[1] = {4};

    clear_error();
    cr_assert_null(random_poisson(1, shape, -1.0));
    cr_assert_not_null(strstr(last_error(), "random_poisson: lambda (-1)"));
    cr_assert_null(random_poisson(1, shape, 2e7));
    cr_assert_null(random_poisson(1, shape, NAN));
}

Test(random_discrete, same_seed_same_tensor)
{
    uint64_t shape[1] = {12};
    tensor_t *a;
    tensor_t *b;

    random_seed(6);
    a = random_poisson(1, shape, 7.0);
    random_seed(6);
    b = random_poisson(1, shape, 7.0);
    cr_assert(tensor_equal_exact(a, b));
    tensor_release(a);
    tensor_release(b);
}
