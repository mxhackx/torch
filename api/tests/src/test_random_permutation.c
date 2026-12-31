/*
** EPITECH PROJECT, 2026
** tensor_backend
** File description:
** random_permutation unit tests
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

Test(random_permutation, contains_each_value_once)
{
    tensor_t *t;
    int seen[100] = {0};

    random_seed(1);
    t = random_permutation(100);
    cr_assert_not_null(t, "%s", last_error());
    cr_assert_eq(tensor_dtype(t), DT_INT64);
    cr_assert_eq(tensor_numel(t), 100);
    for (int64_t i = 0; i < 100; i++){
        int64_t v = read_at(t, i);

        cr_assert(v >= 0 && v < 100);
        seen[v]++;
    }
    for (int k = 0; k < 100; k++)
        cr_assert_eq(seen[k], 1);
    tensor_release(t);
}

Test(random_permutation, is_actually_shuffled)
{
    tensor_t *t;
    int fixed = 0;

    random_seed(2);
    t = random_permutation(100);
    for (int64_t i = 0; i < 100; i++)
        fixed += read_at(t, i) == i;
    cr_assert_lt(fixed, 20);
    tensor_release(t);
}

Test(random_permutation, all_orders_of_three_appear)
{
    int counts[3][3][3] = {{{0}}};

    random_seed(3);
    for (int n = 0; n < 6000; n++){
        tensor_t *t = random_permutation(3);

        counts[read_at(t, 0)][read_at(t, 1)][read_at(t, 2)]++;
        tensor_release(t);
    }
    cr_assert_gt(counts[0][1][2], 800);
    cr_assert_gt(counts[0][2][1], 800);
    cr_assert_gt(counts[1][0][2], 800);
    cr_assert_gt(counts[1][2][0], 800);
    cr_assert_gt(counts[2][0][1], 800);
    cr_assert_gt(counts[2][1][0], 800);
}

Test(random_permutation, sizes_zero_and_one)
{
    tensor_t *empty = random_permutation(0);
    tensor_t *one = random_permutation(1);

    cr_assert_not_null(empty, "%s", last_error());
    cr_assert_eq(tensor_numel(empty), 0);
    cr_assert_not_null(one, "%s", last_error());
    cr_assert_eq(read_at(one, 0), 0);
    tensor_release(empty);
    tensor_release(one);
}

Test(random_permutation, same_seed_same_permutation)
{
    tensor_t *a;
    tensor_t *b;

    random_seed(4);
    a = random_permutation(50);
    random_seed(4);
    b = random_permutation(50);
    cr_assert(tensor_equal_exact(a, b));
    tensor_release(a);
    tensor_release(b);
}
