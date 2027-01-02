/*
** EPITECH PROJECT, 2026
** tensor_backend
** File description:
** cuddle unit tests: accès aux cellules, copie et libération
*/
#include "main.h"
#include "../../src/cuddle/include/proto.h"
#include <criterion/criterion.h>
#include <string.h>

/* Criterion lance les tests en parallèle : chaque test a ses propres fichiers. */
static char CSV[128];
static char OUT[128];

static void init_paths(void)
{
    snprintf(CSV, sizeof(CSV), "/tmp/frost_cuddle_%s_%s.csv",
        criterion_current_test->category, criterion_current_test->name);
    snprintf(OUT, sizeof(OUT), "/tmp/frost_cuddle_%s_%s_out.csv",
        criterion_current_test->category, criterion_current_test->name);
}

static void write_file(const char *path, const char *text)
{
    FILE *f;

    init_paths();
    f = fopen(path, "wb");
    cr_assert_not_null(f);
    fputs(text, f);
    fclose(f);
}

static const char *DATA =
    "name,age,score,city,ok\n"
    "Ana,31,12.5,Paris,true\n"
    "Bob,25,,Lyon,false\r\n"
    "\"Doe, Jane\",47,18.25,Paris,true\n"
    "Eve,,9.0,Nice,true\n"
    "Zed,25,14.75,Lyon,false\n";

static dataframe_t *load(void)
{
    dataframe_t *df;

    init_paths();
    write_file(CSV, DATA);
    df = df_read_csv(CSV, ',');
    cr_assert_not_null(df, "%s", last_error());
    return df;
}

Test(cuddle_access, errors)
{
    dataframe_t *df = load();
    int64_t i;
    double d;

    cr_assert_not(df_get_int(df, 0, "score", &i));
    cr_assert_not(df_get_int(df, 9, "age", &i));
    cr_assert_not_null(strstr(last_error(), "out of range"));
    cr_assert_not(df_get_float(df, 0, "name", &d));
    cr_assert_null(df_get_string(df, 0, "age"));
    cr_assert_null(df_get_string(df, 0, "nope"));
    cr_assert_not_null(strstr(last_error(), "'nope' not found"));
    cr_assert_eq(df_column_index(df, "city"), 3);
    cr_assert_eq(df_column_index(df, "zzz"), -1);
    df_free(df);
}

Test(cuddle_access, copy_and_free_null)
{
    dataframe_t *df = load();
    dataframe_t *c = df_copy(df);

    cr_assert_str_eq(df_get_string(c, 2, "name"), "Doe, Jane");
    cr_assert_null(df_copy(NULL));
    df_free(c); df_free(df);
    df_free(NULL);
}
