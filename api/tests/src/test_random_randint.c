/*
** EPITECH PROJECT, 2026
** tensor_backend
** File description:
** random_randint unit tests
*/
#include "main.h"
#include "../../src/random/include/proto.h"
#include <criterion/criterion.h>

static int64_t read_at(const tensor_t *t, int64_t i)
{
    int64_t idx[1] = {i};
    int64_t v = 0;

    cr_assert(tensor_get(t, idx, 1, &v), "%s", last_error());
    return v;
}

Test(random_randint, values_stay_in_range_and_cover_it)
{
    uint64_t shape[1] = {2000};
    int seen[6] = {0};
    tensor_t *t;

    random_seed(1);
    t = random_randint(1, shape, 0, 6);
    cr_assert_not_null(t, "%s", last_error());
    cr_assert_eq(tensor_dtype(t), DT_INT64);
    for (int64_t i = 0; i < 2000; i++){
        int64_t v = read_at(t, i);

        cr_assert(v >= 0 && v < 6, "value %ld out of [0, 6[", (long)v);
        seen[v]++;
    }
    for (int k = 0; k < 6; k++)
        cr_assert_gt(seen[k], 250, "value %d seen only %d times", k, seen[k]);
    tensor_release(t);
}

Test(random_randint, negative_bounds)
{
    uint64_t shape[1] = {500};
    tensor_t *t;

    random_seed(2);
    t = random_randint(1, shape, -10, -5);
    cr_assert_not_null(t, "%s", last_error());
    for (int64_t i = 0; i < 500; i++){
        int64_t v = read_at(t, i);

        cr_assert(v >= -10 && v < -5, "value %ld out of [-10, -5[", (long)v);
    }
    tensor_release(t);
}

Test(random_randint, bounds_around_zero)
{
    uint64_t shape[1] = {500};
    tensor_t *t;
    int neg = 0;
    int pos = 0;

    random_seed(3);
    t = random_randint(1, shape, -3, 4);
    cr_assert_not_null(t);
    for (int64_t i = 0; i < 500; i++){
        int64_t v = read_at(t, i);

        cr_assert(v >= -3 && v < 4);
        neg += v < 0;
        pos += v > 0;
    }
    cr_assert_gt(neg, 0);
    cr_assert_gt(pos, 0);
    tensor_release(t);
}

Test(random_randint, single_value_range)
{
    uint64_t shape[1] = {20};
    tensor_t *t = random_randint(1, shape, 7, 8);

    cr_assert_not_null(t, "%s", last_error());
    for (int64_t i = 0; i < 20; i++)
        cr_assert_eq(read_at(t, i), 7);
    tensor_release(t);
}

Test(random_randint, full_int64_range)
{
    uint64_t shape[1] = {100};
    tensor_t *t;
    int differ = 0;

    random_seed(4);
    t = random_randint(1, shape, INT64_MIN, INT64_MAX);
    cr_assert_not_null(t, "%s", last_error());
    for (int64_t i = 1; i < 100; i++)
        differ += read_at(t, i) != read_at(t, i - 1);
    cr_assert_gt(differ, 90);
    tensor_release(t);
}

Test(random_randint, range_wider_than_half_of_int64)
{
    uint64_t shape[1] = {500};
    tensor_t *t;

    random_seed(5);
    t = random_randint(1, shape, -4000000000000000000LL, 4000000000000000000LL);
    cr_assert_not_null(t, "%s", last_error());
    for (int64_t i = 0; i < 500; i++){
        int64_t v = read_at(t, i);

        cr_assert(v >= -4000000000000000000LL && v < 4000000000000000000LL);
    }
    tensor_release(t);
}

Test(random_randint, same_seed_same_tensor)
{
    uint64_t shape[2] = {4, 5};
    tensor_t *a;
    tensor_t *b;

    random_seed(6);
    a = random_randint(2, shape, 0, 100);
    random_seed(6);
    b = random_randint(2, shape, 0, 100);
    cr_assert(tensor_equal_exact(a, b));
    tensor_release(a);
    tensor_release(b);
}

Test(random_randint, low_not_below_high_is_an_error)
{
    uint64_t shape[1] = {4};

    clear_error();
    cr_assert_null(random_randint(1, shape, 5, 5));
    cr_assert_str_eq(last_error(), "random_randint: low (5) must be less than high (5)");
    clear_error();
    cr_assert_null(random_randint(1, shape, 9, -2));
    cr_assert_str_eq(last_error(), "random_randint: low (9) must be less than high (-2)");
}

Test(random_randint, bad_shape_is_an_error)
{
    clear_error();
    cr_assert_null(random_randint(1, NULL, 0, 10));
    cr_assert_neq(strlen(last_error()), 0);
}

Test(random_randint, empty_shape_gives_empty_tensor)
{
    uint64_t shape[1] = {0};
    tensor_t *t = random_randint(1, shape, 0, 10);

    cr_assert_not_null(t, "%s", last_error());
    cr_assert_eq(tensor_numel(t), 0);
    tensor_release(t);
}
