/*
** EPITECH PROJECT, 2026
** tensor_backend
** File description:
** random_seed and random_next_u64 unit tests
*/
#include "main.h"
#include "../../src/random/include/proto.h"
#include <criterion/criterion.h>
#include <pthread.h>

static void *first_two(void *out)
{
    uint64_t *v = out;

    v[0] = random_next_u64();
    v[1] = random_next_u64();
    return NULL;
}

Test(random_seed, matches_reference_values)
{
    random_seed(42);
    cr_assert_eq(random_next_u64(), 0x15780b2e0c2ec716ULL);
    cr_assert_eq(random_next_u64(), 0x6104d9866d113a7eULL);
    cr_assert_eq(random_next_u64(), 0xae17533239e499a1ULL);
}

Test(random_seed, zero_seed_is_valid)
{
    random_seed(0);
    cr_assert_eq(random_next_u64(), 0x99ec5f36cb75f2b4ULL);
    cr_assert_eq(random_next_u64(), 0xbf6e1f784956452aULL);
}

Test(random_seed, same_seed_gives_same_sequence)
{
    uint64_t a[8];

    random_seed(7);
    for (int i = 0; i < 8; i++)
        a[i] = random_next_u64();
    random_seed(7);
    for (int i = 0; i < 8; i++)
        cr_assert_eq(random_next_u64(), a[i]);
}

Test(random_seed, reseed_restarts_after_draws)
{
    uint64_t first;

    random_seed(99);
    first = random_next_u64();
    for (int i = 0; i < 1000; i++)
        random_next_u64();
    random_seed(99);
    cr_assert_eq(random_next_u64(), first);
}

Test(random_seed, close_seeds_give_different_sequences)
{
    random_seed(1);
    uint64_t a = random_next_u64();
    random_seed(2);
    uint64_t b = random_next_u64();

    cr_assert_neq(a, b);
}

Test(random_seed, output_is_not_stuck)
{
    uint64_t prev;
    int distinct = 0;

    random_seed(0);
    prev = random_next_u64();
    for (int i = 0; i < 100; i++){
        uint64_t v = random_next_u64();
        distinct += v != prev;
        prev = v;
    }
    cr_assert_eq(distinct, 100);
}

Test(random_seed, new_thread_starts_from_default_seed)
{
    uint64_t one[2] = {0};
    uint64_t two[2] = {0};
    pthread_t t;

    random_seed(12345);
    pthread_create(&t, NULL, first_two, one);
    pthread_join(t, NULL);
    pthread_create(&t, NULL, first_two, two);
    pthread_join(t, NULL);
    cr_assert_eq(one[0], 0xef33f17055244b74ULL);
    cr_assert_eq(one[1], 0xe1f591112fb5051bULL);
    cr_assert_eq(two[0], one[0]);
    cr_assert_eq(two[1], one[1]);
}

Test(random_seed, seeding_a_thread_leaves_the_others_alone)
{
    uint64_t before;
    uint64_t after;
    uint64_t v[2];
    pthread_t t;

    random_seed(5);
    before = random_next_u64();
    random_seed(5);
    pthread_create(&t, NULL, first_two, v);
    pthread_join(t, NULL);
    after = random_next_u64();
    cr_assert_eq(before, after);
}
