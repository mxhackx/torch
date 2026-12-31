/*
** EPITECH PROJECT, 2026
** tensor_backend
** File description:
** random_randn unit tests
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

static void mean_and_std(const tensor_t *t, double *mean, double *std)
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

Test(random_randn, float64_is_standard_normal)
{
    uint64_t shape[1] = {20000};
    tensor_t *t;
    double mean;
    double std;

    random_seed(1);
    t = random_randn(1, shape, DT_FLOAT64);
    cr_assert_not_null(t, "%s", last_error());
    mean_and_std(t, &mean, &std);
    cr_assert_float_eq(mean, 0.0, 0.03);
    cr_assert_float_eq(std, 1.0, 0.03);
    tensor_release(t);
}

Test(random_randn, float32_is_standard_normal)
{
    uint64_t shape[1] = {20000};
    tensor_t *t;
    double mean;
    double std;

    random_seed(2);
    t = random_randn(1, shape, DT_FLOAT32);
    cr_assert_not_null(t, "%s", last_error());
    cr_assert_eq(tensor_dtype(t), DT_FLOAT32);
    mean_and_std(t, &mean, &std);
    cr_assert_float_eq(mean, 0.0, 0.03);
    cr_assert_float_eq(std, 1.0, 0.03);
    tensor_release(t);
}

Test(random_randn, every_element_is_written)
{
    uint64_t shape[1] = {10};
    tensor_t *t;

    random_seed(3);
    t = random_randn(1, shape, DT_FLOAT64);
    cr_assert_not_null(t);
    for (int64_t i = 0; i < 10; i++)
        for (int64_t j = i + 1; j < 10; j++)
            cr_assert_neq(read_at(t, i), read_at(t, j),
                "elements %ld and %ld are equal", (long)i, (long)j);
    tensor_release(t);
}

Test(random_randn, odd_size_works)
{
    uint64_t shape[1] = {7};
    tensor_t *t;

    random_seed(4);
    t = random_randn(1, shape, DT_FLOAT64);
    cr_assert_not_null(t, "%s", last_error());
    cr_assert_eq(tensor_numel(t), 7);
    tensor_release(t);
}

Test(random_randn, one_element)
{
    uint64_t shape[1] = {1};
    tensor_t *t = random_randn(1, shape, DT_FLOAT64);

    cr_assert_not_null(t, "%s", last_error());
    cr_assert(isfinite(read_at(t, 0)));
    tensor_release(t);
}

Test(random_randn, same_seed_same_tensor)
{
    uint64_t shape[2] = {5, 4};
    tensor_t *a;
    tensor_t *b;

    random_seed(5);
    a = random_randn(2, shape, DT_FLOAT64);
    random_seed(5);
    b = random_randn(2, shape, DT_FLOAT64);
    cr_assert(tensor_equal_exact(a, b));
    tensor_release(a);
    tensor_release(b);
}

Test(random_randn, integer_dtype_is_an_error)
{
    uint64_t shape[1] = {4};

    clear_error();
    cr_assert_null(random_randn(1, shape, DT_INT64));
    cr_assert_str_eq(last_error(), "random_randn: dtype int64 is not a float type");
}

Test(random_randn, empty_shape_gives_empty_tensor)
{
    uint64_t shape[1] = {0};
    tensor_t *t = random_randn(1, shape, DT_FLOAT64);

    cr_assert_not_null(t, "%s", last_error());
    cr_assert_eq(tensor_numel(t), 0);
    tensor_release(t);
}
