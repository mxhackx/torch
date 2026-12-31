/*
** EPITECH PROJECT, 2026
** tensor_backend
** File description:
** autograd_next_id and grad mode unit tests
*/
#include "main.h"
#include "../../src/autograd/include/proto.h"
#include <criterion/criterion.h>
#include <pthread.h>

typedef struct {
    bool initial;
    bool after_set;
    uint64_t first_id;
} thread_result_t;

static void *thread_state(void *arg)
{
    thread_result_t *r = arg;

    r->initial = autograd_is_grad_enabled();
    autograd_set_grad_enabled(false);
    r->after_set = autograd_is_grad_enabled();
    r->first_id = autograd_next_id();
    return NULL;
}

Test(autograd_state, ids_start_above_zero_and_increase)
{
    uint64_t a = autograd_next_id();
    uint64_t b = autograd_next_id();
    uint64_t c = autograd_next_id();

    cr_assert_gt(a, 0);
    cr_assert_eq(b, a + 1);
    cr_assert_eq(c, b + 1);
}

Test(autograd_state, grad_is_enabled_by_default)
{
    cr_assert(autograd_is_grad_enabled());
}

Test(autograd_state, set_returns_the_previous_state)
{
    cr_assert(autograd_set_grad_enabled(false));
    cr_assert_not(autograd_is_grad_enabled());
    cr_assert_not(autograd_set_grad_enabled(true));
    cr_assert(autograd_is_grad_enabled());
}

Test(autograd_state, nested_sections_restore_each_level)
{
    bool outer = autograd_set_grad_enabled(false);
    bool inner = autograd_set_grad_enabled(false);

    cr_assert(outer);
    cr_assert_not(inner);
    autograd_set_grad_enabled(inner);
    cr_assert_not(autograd_is_grad_enabled());
    autograd_set_grad_enabled(outer);
    cr_assert(autograd_is_grad_enabled());
}

Test(autograd_state, another_thread_has_its_own_state)
{
    pthread_t t;
    thread_result_t r = {false, true, 0};
    uint64_t before = autograd_next_id();

    pthread_create(&t, NULL, thread_state, &r);
    pthread_join(t, NULL);
    cr_assert(r.initial, "a new thread starts with the graph enabled");
    cr_assert_not(r.after_set);
    cr_assert_eq(r.first_id, 1, "each thread counts its own ids");
    cr_assert(autograd_is_grad_enabled(), "the thread did not change this one");
    cr_assert_eq(autograd_next_id(), before + 1);
}
