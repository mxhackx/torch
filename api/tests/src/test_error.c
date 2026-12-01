/*
** EPITECH PROJECT, 2026
** tensor_backend
** File description:
** error module unit tests
*/
#include "main.h"
#include <criterion/criterion.h>
#include <pthread.h>

Test(error, empty_by_default)
{
    cr_assert_not_null(last_error());
    cr_assert_str_empty(last_error());
}

Test(error, set_formats_the_message)
{
    set_error("f: %d and %s", 42, "text");
    cr_assert_str_eq(last_error(), "f: 42 and text");
}

Test(error, set_replaces_the_previous_message)
{
    set_error("a long first message");
    set_error("short");
    cr_assert_str_eq(last_error(), "short");
}

Test(error, clear)
{
    set_error("something");
    clear_error();
    cr_assert_str_empty(last_error());
}

Test(error, long_message_is_truncated)
{
    char text[1000];

    memset(text, 'a', sizeof(text) - 1);
    text[sizeof(text) - 1] = '\0';
    set_error("%s", text);
    cr_assert_eq(strlen(last_error()), 255);
    cr_assert_arr_eq(last_error(), text, 255);
}

static void *other_thread(void *seen_empty)
{
    *(bool *)seen_empty = last_error()[0] == '\0';
    set_error("from the other thread");
    return NULL;
}

Test(error, one_message_per_thread)
{
    pthread_t thread;
    bool seen_empty = false;

    set_error("from the main thread");
    cr_assert_eq(pthread_create(&thread, NULL, other_thread, &seen_empty), 0);
    cr_assert_eq(pthread_join(thread, NULL), 0);
    cr_assert(seen_empty);
    cr_assert_str_eq(last_error(), "from the main thread");
}
