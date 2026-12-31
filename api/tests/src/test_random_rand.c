/*
** EPITECH PROJECT, 2026
** tensor_backend
** File description:
** random_rand unit tests
*/
#include "main.h"
#include "../../src/random/include/proto.h"
#include <criterion/criterion.h>

static double read_at(const tensor_t *t, int64_t i, int64_t j)
{
    int64_t idx[2] = {i, j};
    union { float f; double d; } v = {0};

    cr_assert(tensor_get(t, idx, 2, &v), "%s", last_error());
    return tensor_dtype(t) == DT_FLOAT32 ? (double)v.f : v.d;
}

static void check_unit_interval(const tensor_t *t, uint64_t rows, uint64_t cols)
{
    double sum = 0;

    for (uint64_t i = 0; i < rows; i++)
        for (uint64_t j = 0; j < cols; j++){
            double v = read_at(t, (int64_t)i, (int64_t)j);

            cr_assert_geq(v, 0.0);
            cr_assert_lt(v, 1.0);
            sum += v;
        }
    cr_assert_float_eq(sum / (double)(rows * cols), 0.5, 0.02);
}

Test(random_rand, float64_in_unit_interval)
{
    uint64_t shape[2] = {100, 100};
    tensor_t *t;

    random_seed(1);
    t = random_rand(2, shape, DT_FLOAT64);
    cr_assert_not_null(t, "%s", last_error());
    cr_assert_eq(tensor_dtype(t), DT_FLOAT64);
    cr_assert_eq(tensor_numel(t), 10000);
    check_unit_interval(t, 100, 100);
    tensor_release(t);
}

Test(random_rand, float32_in_unit_interval)
{
    uint64_t shape[2] = {100, 100};
    tensor_t *t;

    random_seed(2);
    t = random_rand(2, shape, DT_FLOAT32);
    cr_assert_not_null(t, "%s", last_error());
    cr_assert_eq(tensor_dtype(t), DT_FLOAT32);
    check_unit_interval(t, 100, 100);
    tensor_release(t);
}

Test(random_rand, same_seed_same_tensor)
{
    uint64_t shape[2] = {5, 4};
    tensor_t *a;
    tensor_t *b;

    random_seed(3);
    a = random_rand(2, shape, DT_FLOAT64);
    random_seed(3);
    b = random_rand(2, shape, DT_FLOAT64);
    cr_assert(tensor_equal_exact(a, b));
    random_seed(4);
    tensor_release(b);
    b = random_rand(2, shape, DT_FLOAT64);
    cr_assert_not(tensor_equal_exact(a, b));
    tensor_release(a);
    tensor_release(b);
}

Test(random_rand, successive_draws_differ)
{
    uint64_t shape[2] = {3, 3};
    tensor_t *a;
    tensor_t *b;

    random_seed(5);
    a = random_rand(2, shape, DT_FLOAT64);
    b = random_rand(2, shape, DT_FLOAT64);
    cr_assert_not(tensor_equal_exact(a, b));
    tensor_release(a);
    tensor_release(b);
}

Test(random_rand, empty_shape_gives_empty_tensor)
{
    uint64_t shape[2] = {0, 3};
    tensor_t *t = random_rand(2, shape, DT_FLOAT64);

    cr_assert_not_null(t, "%s", last_error());
    cr_assert_eq(tensor_numel(t), 0);
    tensor_release(t);
}

Test(random_rand, integer_dtype_is_an_error)
{
    uint64_t shape[1] = {4};

    clear_error();
    cr_assert_null(random_rand(1, shape, DT_INT32));
    cr_assert_str_eq(last_error(), "random_rand: dtype int32 is not a float type");
}

Test(random_rand, invalid_dtype_is_an_error)
{
    uint64_t shape[1] = {4};

    clear_error();
    cr_assert_null(random_rand(1, shape, (dtype_t)99));
    cr_assert_not_null(strstr(last_error(), "random_rand"));
}

Test(random_rand, bad_shape_is_an_error)
{
    clear_error();
    cr_assert_null(random_rand(2, NULL, DT_FLOAT64));
    cr_assert_neq(strlen(last_error()), 0);
}
