/*
** EPITECH PROJECT, 2026
** tensor_backend
** File description:
** random_shuffle unit tests
*/
#include "main.h"
#include "../../src/random/include/proto.h"
#include <criterion/criterion.h>

static int32_t at1(const tensor_t *t, int64_t i)
{
    int64_t idx[1] = {i};
    int32_t v = 0;

    cr_assert(tensor_get(t, idx, 1, &v), "%s", last_error());
    return v;
}

static int32_t at2(const tensor_t *t, int64_t r, int64_t c)
{
    int64_t idx[2] = {r, c};
    int32_t v = 0;

    cr_assert(tensor_get(t, idx, 2, &v), "%s", last_error());
    return v;
}

static tensor_t *vector(int32_t n)
{
    int32_t data[64];
    uint64_t shape[1] = {(uint64_t)n};

    for (int32_t i = 0; i < n; i++)
        data[i] = i;
    return tensor_from_data(data, (size_t)n * sizeof(int32_t), 1, shape, DT_INT32);
}

/* rows x 3 matrix where row r holds {10r, 10r + 1, 10r + 2} */
static tensor_t *matrix(uint64_t rows)
{
    int32_t data[60];
    uint64_t shape[2] = {rows, 3};

    for (uint64_t r = 0; r < rows; r++)
        for (uint64_t c = 0; c < 3; c++)
            data[r * 3 + c] = (int32_t)(10 * r + c);
    return tensor_from_data(data, rows * 3 * sizeof(int32_t), 2, shape, DT_INT32);
}

Test(random_shuffle, vector_keeps_its_values_in_another_order)
{
    tensor_t *t = vector(50);
    int seen[50] = {0};
    int moved = 0;

    random_seed(1);
    cr_assert(random_shuffle(t, 0), "%s", last_error());
    for (int64_t i = 0; i < 50; i++){
        seen[at1(t, i)]++;
        moved += at1(t, i) != i;
    }
    for (int k = 0; k < 50; k++)
        cr_assert_eq(seen[k], 1);
    cr_assert_gt(moved, 30);
    tensor_release(t);
}

Test(random_shuffle, rows_move_but_stay_whole)
{
    tensor_t *t = matrix(12);
    int seen[12] = {0};

    random_seed(2);
    cr_assert(random_shuffle(t, 0), "%s", last_error());
    for (int64_t r = 0; r < 12; r++){
        int32_t first = at2(t, r, 0);

        cr_assert_eq(first % 10, 0);
        cr_assert_eq(at2(t, r, 1), first + 1);
        cr_assert_eq(at2(t, r, 2), first + 2);
        seen[first / 10]++;
    }
    for (int k = 0; k < 12; k++)
        cr_assert_eq(seen[k], 1);
    tensor_release(t);
}

Test(random_shuffle, columns_with_axis_one_and_minus_one)
{
    tensor_t *a = matrix(4);
    tensor_t *b = matrix(4);

    random_seed(3);
    cr_assert(random_shuffle(a, 1), "%s", last_error());
    random_seed(3);
    cr_assert(random_shuffle(b, -1), "%s", last_error());
    cr_assert(tensor_equal_exact(a, b));
    for (int64_t r = 0; r < 4; r++){
        int seen[3] = {0};

        for (int64_t c = 0; c < 3; c++)
            seen[at2(a, r, c) - 10 * r]++;
        cr_assert(seen[0] == 1 && seen[1] == 1 && seen[2] == 1);
    }
    tensor_release(a);
    tensor_release(b);
}

Test(random_shuffle, works_on_a_strided_view)
{
    tensor_t *base = vector(10);
    tensor_t *even = tensor_slice(base, 0, 0, 10, 2);
    int seen[10] = {0};

    random_seed(4);
    cr_assert_not_null(even, "%s", last_error());
    cr_assert(random_shuffle(even, 0), "%s", last_error());
    for (int64_t i = 0; i < 10; i++)
        seen[at1(base, i)]++;
    for (int k = 0; k < 10; k++)
        cr_assert_eq(seen[k], 1);
    for (int64_t i = 1; i < 10; i += 2)
        cr_assert_eq(at1(base, i), i, "odd position %ld was touched", (long)i);
    tensor_release(even);
    tensor_release(base);
}

Test(random_shuffle, every_order_of_three_appears)
{
    int counts[3][3][3] = {{{0}}};

    random_seed(5);
    for (int n = 0; n < 6000; n++){
        tensor_t *t = vector(3);

        random_shuffle(t, 0);
        counts[at1(t, 0)][at1(t, 1)][at1(t, 2)]++;
        tensor_release(t);
    }
    cr_assert_gt(counts[0][1][2], 800);
    cr_assert_gt(counts[0][2][1], 800);
    cr_assert_gt(counts[1][0][2], 800);
    cr_assert_gt(counts[1][2][0], 800);
    cr_assert_gt(counts[2][0][1], 800);
    cr_assert_gt(counts[2][1][0], 800);
}

Test(random_shuffle, same_seed_same_order)
{
    tensor_t *a = vector(30);
    tensor_t *b = vector(30);

    random_seed(6);
    random_shuffle(a, 0);
    random_seed(6);
    random_shuffle(b, 0);
    cr_assert(tensor_equal_exact(a, b));
    tensor_release(a);
    tensor_release(b);
}

Test(random_shuffle, nothing_to_do_is_a_success)
{
    tensor_t *one = vector(1);
    uint64_t shape[2] = {0, 3};
    tensor_t *empty = tensor_zeros(2, shape, DT_INT32);

    cr_assert(random_shuffle(one, 0), "%s", last_error());
    cr_assert_eq(at1(one, 0), 0);
    cr_assert(random_shuffle(empty, 0), "%s", last_error());
    cr_assert(random_shuffle(empty, 1), "%s", last_error());
    tensor_release(one);
    tensor_release(empty);
}

Test(random_shuffle, float64_elements)
{
    double data[4] = {1.5, 2.5, 3.5, 4.5};
    uint64_t shape[1] = {4};
    tensor_t *t = tensor_from_data(data, sizeof(data), 1, shape, DT_FLOAT64);
    double sum = 0;

    cr_assert(random_shuffle(t, 0), "%s", last_error());
    for (int64_t i = 0; i < 4; i++){
        double v = 0;

        tensor_get(t, &i, 1, &v);
        sum += v;
    }
    cr_assert_float_eq(sum, 12.0, 1e-12);
    tensor_release(t);
}

Test(random_shuffle, errors)
{
    tensor_t *t = matrix(3);

    clear_error();
    cr_assert_not(random_shuffle(NULL, 0));
    cr_assert_not_null(strstr(last_error(), "random_shuffle: tensor is NULL"));
    cr_assert_not(random_shuffle(t, 2));
    cr_assert_str_eq(last_error(),
        "random_shuffle: axis 2 is out of range for a tensor of 2 dimensions");
    cr_assert_not(random_shuffle(t, -3));
    tensor_release(t);
}
