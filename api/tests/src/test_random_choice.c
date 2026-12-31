/*
** EPITECH PROJECT, 2026
** tensor_backend
** File description:
** random_choice unit tests
*/
#include "main.h"
#include "../../src/random/include/proto.h"
#include <criterion/criterion.h>
#include <math.h>

static int32_t read_i32(const tensor_t *t, int64_t i)
{
    int64_t idx[1] = {i};
    int32_t v = 0;

    cr_assert(tensor_get(t, idx, 1, &v), "%s", last_error());
    return v;
}

static tensor_t *ints(const int32_t *values, uint64_t n)
{
    tensor_t *t = tensor_from_data(values, n * sizeof(int32_t), 1, &n, DT_INT32);

    cr_assert_not_null(t, "%s", last_error());
    return t;
}

static tensor_t *weights(const double *values, uint64_t n)
{
    tensor_t *t = tensor_from_data(values, n * sizeof(double), 1, &n, DT_FLOAT64);

    cr_assert_not_null(t, "%s", last_error());
    return t;
}

Test(random_choice, with_replacement_stays_in_the_source)
{
    int32_t src[4] = {10, 20, 30, 40};
    tensor_t *t = ints(src, 4);
    tensor_t *out;
    int seen[4] = {0};

    random_seed(1);
    out = random_choice(t, 4000, true, NULL);
    cr_assert_not_null(out, "%s", last_error());
    cr_assert_eq(tensor_dtype(out), DT_INT32);
    cr_assert_eq(tensor_numel(out), 4000);
    for (int64_t i = 0; i < 4000; i++)
        seen[read_i32(out, i) / 10 - 1]++;
    for (int k = 0; k < 4; k++)
        cr_assert_gt(seen[k], 800);
    tensor_release(out);
    tensor_release(t);
}

Test(random_choice, more_than_the_source_is_fine_with_replacement)
{
    int32_t src[2] = {1, 2};
    tensor_t *t = ints(src, 2);
    tensor_t *out = random_choice(t, 50, true, NULL);

    cr_assert_not_null(out, "%s", last_error());
    cr_assert_eq(tensor_numel(out), 50);
    tensor_release(out);
    tensor_release(t);
}

Test(random_choice, without_replacement_gives_distinct_elements)
{
    int32_t src[10] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
    tensor_t *t = ints(src, 10);
    tensor_t *out;
    int seen[10] = {0};

    random_seed(2);
    out = random_choice(t, 10, false, NULL);
    cr_assert_not_null(out, "%s", last_error());
    for (int64_t i = 0; i < 10; i++)
        seen[read_i32(out, i)]++;
    for (int k = 0; k < 10; k++)
        cr_assert_eq(seen[k], 1);
    tensor_release(out);
    tensor_release(t);
}

Test(random_choice, zero_count_gives_an_empty_tensor)
{
    int32_t src[3] = {1, 2, 3};
    tensor_t *t = ints(src, 3);
    tensor_t *out = random_choice(t, 0, false, NULL);

    cr_assert_not_null(out, "%s", last_error());
    cr_assert_eq(tensor_numel(out), 0);
    tensor_release(out);
    tensor_release(t);
}

Test(random_choice, weights_drive_the_frequencies)
{
    int32_t src[3] = {0, 1, 2};
    double p[3] = {0.1, 0.0, 0.9};
    tensor_t *t = ints(src, 3);
    tensor_t *w = weights(p, 3);
    tensor_t *out;
    int seen[3] = {0};

    random_seed(3);
    out = random_choice(t, 10000, true, w);
    cr_assert_not_null(out, "%s", last_error());
    for (int64_t i = 0; i < 10000; i++)
        seen[read_i32(out, i)]++;
    cr_assert_eq(seen[1], 0);
    cr_assert_float_eq(seen[0] / 10000.0, 0.1, 0.02);
    cr_assert_float_eq(seen[2] / 10000.0, 0.9, 0.02);
    tensor_release(out);
    tensor_release(w);
    tensor_release(t);
}

Test(random_choice, weights_do_not_need_to_sum_to_one)
{
    int32_t src[2] = {0, 1};
    double p[2] = {3.0, 1.0};
    tensor_t *t = ints(src, 2);
    tensor_t *w = weights(p, 2);
    tensor_t *out;
    int zeros = 0;

    random_seed(4);
    out = random_choice(t, 10000, true, w);
    cr_assert_not_null(out, "%s", last_error());
    for (int64_t i = 0; i < 10000; i++)
        zeros += read_i32(out, i) == 0;
    cr_assert_float_eq(zeros / 10000.0, 0.75, 0.02);
    tensor_release(out);
    tensor_release(w);
    tensor_release(t);
}

Test(random_choice, weighted_without_replacement_skips_zero_weights)
{
    int32_t src[4] = {0, 1, 2, 3};
    double p[4] = {1.0, 0.0, 5.0, 2.0};
    tensor_t *t = ints(src, 4);
    tensor_t *w = weights(p, 4);
    tensor_t *out;
    int seen[4] = {0};

    random_seed(5);
    out = random_choice(t, 3, false, w);
    cr_assert_not_null(out, "%s", last_error());
    for (int64_t i = 0; i < 3; i++)
        seen[read_i32(out, i)]++;
    cr_assert_eq(seen[0], 1);
    cr_assert_eq(seen[1], 0);
    cr_assert_eq(seen[2], 1);
    cr_assert_eq(seen[3], 1);
    tensor_release(out);
    tensor_release(w);
    tensor_release(t);
}

Test(random_choice, weighted_without_replacement_favours_heavy_weights)
{
    int32_t src[3] = {0, 1, 2};
    double p[3] = {1.0, 1.0, 98.0};
    tensor_t *t = ints(src, 3);
    tensor_t *w = weights(p, 3);
    int first_is_heavy = 0;

    random_seed(6);
    for (int n = 0; n < 1000; n++){
        tensor_t *out = random_choice(t, 1, false, w);

        first_is_heavy += read_i32(out, 0) == 2;
        tensor_release(out);
    }
    cr_assert_gt(first_is_heavy, 940);
    tensor_release(w);
    tensor_release(t);
}

Test(random_choice, works_on_a_strided_view)
{
    int32_t src[6] = {0, 1, 2, 3, 4, 5};
    tensor_t *base = ints(src, 6);
    tensor_t *even = tensor_slice(base, 0, 0, 6, 2);
    tensor_t *out;

    cr_assert_not_null(even, "%s", last_error());
    out = random_choice(even, 30, true, NULL);
    cr_assert_not_null(out, "%s", last_error());
    for (int64_t i = 0; i < 30; i++)
        cr_assert(read_i32(out, i) % 2 == 0, "got %d", read_i32(out, i));
    tensor_release(out);
    tensor_release(even);
    tensor_release(base);
}

Test(random_choice, same_seed_same_result)
{
    int32_t src[5] = {1, 2, 3, 4, 5};
    tensor_t *t = ints(src, 5);
    tensor_t *a;
    tensor_t *b;

    random_seed(7);
    a = random_choice(t, 8, true, NULL);
    random_seed(7);
    b = random_choice(t, 8, true, NULL);
    cr_assert(tensor_equal_exact(a, b));
    tensor_release(a);
    tensor_release(b);
    tensor_release(t);
}

Test(random_choice, errors)
{
    int32_t src[3] = {1, 2, 3};
    double bad[3] = {1.0, -1.0, 1.0};
    double zeros[3] = {0.0, 0.0, 0.0};
    double nan3[3] = {1.0, NAN, 1.0};
    double two[2] = {1.0, 1.0};
    uint64_t shape[2] = {1, 3};
    tensor_t *t = ints(src, 3);
    tensor_t *matrix = tensor_from_data(src, sizeof(src), 2, shape, DT_INT32);
    tensor_t *w;

    clear_error();
    cr_assert_null(random_choice(NULL, 1, true, NULL));
    cr_assert_not_null(strstr(last_error(), "random_choice: tensor is NULL"));
    cr_assert_null(random_choice(matrix, 1, true, NULL));
    cr_assert_not_null(strstr(last_error(), "must be a non-empty 1-D tensor"));
    cr_assert_null(random_choice(t, 4, false, NULL));
    cr_assert_str_eq(last_error(), "random_choice: cannot take 4 elements without replacement from 3");
    w = weights(bad, 3);
    cr_assert_null(random_choice(t, 1, true, w));
    cr_assert_not_null(strstr(last_error(), "probs[1] = -1"));
    tensor_release(w);
    w = weights(zeros, 3);
    cr_assert_null(random_choice(t, 1, true, w));
    cr_assert_not_null(strstr(last_error(), "sum to 0"));
    tensor_release(w);
    w = weights(nan3, 3);
    cr_assert_null(random_choice(t, 1, true, w));
    tensor_release(w);
    w = weights(two, 2);
    cr_assert_null(random_choice(t, 1, true, w));
    cr_assert_not_null(strstr(last_error(), "probs must be a 1-D float tensor of 3 elements"));
    tensor_release(w);
    tensor_release(matrix);
    tensor_release(t);
}

Test(random_choice, not_enough_non_zero_weights_without_replacement)
{
    int32_t src[3] = {1, 2, 3};
    double p[3] = {1.0, 0.0, 0.0};
    tensor_t *t = ints(src, 3);
    tensor_t *w = weights(p, 3);

    clear_error();
    cr_assert_null(random_choice(t, 2, false, w));
    cr_assert_str_eq(last_error(),
        "random_choice: only 1 probabilities are non-zero, 2 requested without replacement");
    tensor_release(w);
    tensor_release(t);
}

Test(random_choice, empty_source_is_an_error)
{
    uint64_t shape[1] = {0};
    tensor_t *t = tensor_zeros(1, shape, DT_INT32);

    clear_error();
    cr_assert_null(random_choice(t, 1, true, NULL));
    cr_assert_not_null(strstr(last_error(), "non-empty"));
    tensor_release(t);
}
