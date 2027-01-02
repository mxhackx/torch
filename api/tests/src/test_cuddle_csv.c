/*
** EPITECH PROJECT, 2026
** tensor_backend
** File description:
** cuddle unit tests: lecture et écriture de CSV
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

static double at(const dataframe_t *df, size_t row, const char *col)
{
    double v = NAN;

    df_get_float(df, row, col, &v);
    return v;
}

Test(cuddle_csv, types_missing_and_quotes)
{
    dataframe_t *df = load();
    int64_t age;

    cr_assert_eq(df->nrows, 5);
    cr_assert_eq(df->ncols, 5);
    cr_assert_eq(df->cols[0].type, COL_STRING);
    cr_assert_eq(df->cols[1].type, DT_INT64);
    cr_assert_eq(df->cols[2].type, DT_FLOAT64);
    cr_assert_eq(df->cols[3].type, COL_STRING);
    cr_assert_eq(df->cols[4].type, DT_BOOL);
    cr_assert_str_eq(df_get_string(df, 2, "name"), "Doe, Jane");
    cr_assert(df_get_int(df, 0, "age", &age));
    cr_assert_eq(age, 31);
    cr_assert(df_is_null(df, 1, "score"));
    cr_assert(df_is_null(df, 3, "age"));
    cr_assert_not(df_is_null(df, 0, "age"));
    cr_assert_float_eq(at(df, 2, "score"), 18.25, 0);
    df_free(df);
}

Test(cuddle_csv, errors)
{
    dataframe_t *df;

    cr_assert_null(df_read_csv("/tmp/cuddle_no_such_file.csv", ','));
    cr_assert_not_null(strstr(last_error(), "cannot open"));
    cr_assert_null(df_read_csv(NULL, ','));
    write_file(CSV, "");
    cr_assert_null(df_read_csv(CSV, ','));
    cr_assert_not_null(strstr(last_error(), "empty"));
    write_file(CSV, "a,b\n1,2\n3\n");
    cr_assert_null(df_read_csv(CSV, ','));
    cr_assert_not_null(strstr(last_error(), "line 3"));
    write_file(CSV, "a;b\n1;x\n");
    df = df_read_csv(CSV, ';');
    cr_assert_not_null(df);
    cr_assert_eq(df->cols[0].type, DT_INT64);
    df_free(df);
    write_file(CSV, "a,b\n");
    df = df_read_csv(CSV, ',');
    cr_assert_not_null(df);
    cr_assert_eq(df->nrows, 0);
    df_free(df);
}

Test(cuddle_csv, write_then_read_round_trip)
{
    dataframe_t *df = load();
    dataframe_t *back;

    cr_assert(df_write_csv(df, OUT, ','), "%s", last_error());
    back = df_read_csv(OUT, ',');
    cr_assert_not_null(back, "%s", last_error());
    cr_assert_eq(back->nrows, 5);
    cr_assert_str_eq(df_get_string(back, 2, "name"), "Doe, Jane");
    cr_assert_float_eq(at(back, 4, "score"), 14.75, 0);
    cr_assert(df_is_null(back, 1, "score"));
    cr_assert_eq(back->cols[4].type, DT_BOOL);
    cr_assert_not(df_write_csv(df, "/nonexistent_dir/x.csv", ','));
    df_free(back);
    df_free(df);
}
