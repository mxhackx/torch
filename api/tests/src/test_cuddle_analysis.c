/*
** EPITECH PROJECT, 2026
** tensor_backend
** File description:
** cuddle unit tests: groupby, valeurs distinctes, describe, corr, print et info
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

Test(cuddle_analysis, groupby_aggregations)
{
    dataframe_t *df = load();
    const char *cols[2] = {"age", "score"};
    dataframe_t *mean = df_groupby(df, "city", cols, 2, AGG_MEAN);
    dataframe_t *sum = df_groupby(df, "city", cols, 2, AGG_SUM);
    dataframe_t *cnt = df_groupby(df, "city", cols, 2, AGG_COUNT);
    dataframe_t *mx = df_groupby(df, "city", cols, 2, AGG_MAX);

    cr_assert_eq(mean->nrows, 3);
    cr_assert_str_eq(df_get_string(mean, 0, "city"), "Lyon");
    cr_assert_float_eq(at(mean, 0, "age"), 25.0, 1e-12);
    cr_assert_float_eq(at(mean, 0, "score"), 14.75, 1e-12);
    cr_assert_float_eq(at(mean, 2, "age"), 39.0, 1e-12);
    cr_assert_float_eq(at(mean, 2, "score"), 15.375, 1e-12);
    cr_assert(df_is_null(mean, 1, "age"));
    cr_assert_float_eq(at(sum, 1, "age"), 0.0, 0);
    cr_assert_float_eq(at(sum, 2, "score"), 30.75, 1e-12);
    cr_assert_eq(cnt->cols[1].type, DT_INT64);
    cr_assert_float_eq(at(cnt, 0, "score"), 1, 0);
    cr_assert_float_eq(at(mx, 2, "age"), 47, 0);
    cr_assert_null(df_groupby(df, "city", (const char *[]){"name"}, 1, AGG_SUM));
    cr_assert_null(df_groupby(df, "nope", cols, 2, AGG_SUM));
    df_free(mean); df_free(sum); df_free(cnt); df_free(mx); df_free(df);
}

Test(cuddle_analysis, unique_and_value_counts)
{
    dataframe_t *df = load();
    dataframe_t *u = df_unique(df, "city");
    dataframe_t *v = df_value_counts(df, "city");
    dataframe_t *ua = df_unique(df, "age");

    cr_assert_eq(u->nrows, 3);
    cr_assert_str_eq(df_get_string(u, 0, "city"), "Paris");
    cr_assert_str_eq(df_get_string(u, 1, "city"), "Lyon");
    cr_assert_str_eq(df_get_string(u, 2, "city"), "Nice");
    cr_assert_eq(v->nrows, 3);
    cr_assert_str_eq(df_get_string(v, 0, "city"), "Paris");
    cr_assert_float_eq(at(v, 0, "count"), 2, 0);
    cr_assert_float_eq(at(v, 2, "count"), 1, 0);
    cr_assert_eq(ua->nrows, 3);
    df_free(u); df_free(v); df_free(ua); df_free(df);
}

Test(cuddle_analysis, describe_and_corr_match_numpy)
{
    dataframe_t *df = load();
    dataframe_t *d = df_describe(df);
    dataframe_t *c = df_corr(df);
    double age[8] = {4, 32.0, 10.392304845413264, 25.0, 25.0, 28.0, 35.0, 47.0};
    double score[8] = {4, 13.625, 3.886407938787006, 9.0, 11.625, 13.625, 15.625, 18.25};

    cr_assert_not_null(d, "%s", last_error());
    cr_assert_eq(d->nrows, 8);
    cr_assert_str_eq(df_get_string(d, 4, "stat"), "25%");
    for (size_t i = 0; i < 8; i++){
        cr_assert_float_eq(at(d, i, "age"), age[i], 1e-12);
        cr_assert_float_eq(at(d, i, "score"), score[i], 1e-12);
    }
    cr_assert_not_null(c, "%s", last_error());
    cr_assert_eq(c->nrows, 3);
    cr_assert_float_eq(at(c, 0, "age"), 1.0, 1e-12);
    cr_assert_float_eq(at(c, 0, "score"), 0.7864878234053545, 1e-12);
    cr_assert_float_eq(at(c, 1, "age"), 0.7864878234053545, 1e-12);
    df_free(d); df_free(c); df_free(df);
}

Test(cuddle_analysis, describe_needs_a_numeric_column)
{
    dataframe_t *df;

    write_file(CSV, "a\nx\ny\n");
    df = df_read_csv(CSV, ',');
    cr_assert_null(df_describe(df));
    cr_assert_null(df_corr(df));
    df_free(df);
}

Test(cuddle_analysis, print_and_info_do_not_crash)
{
    dataframe_t *df = load();

    df_print(df, 3);
    df_info(df);
    df_print(NULL, 3);
    df_info(NULL);
    df_free(df);
}
