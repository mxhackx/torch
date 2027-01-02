/*
** EPITECH PROJECT, 2026
** tensor_backend
** File description:
** cuddle unit tests: colonnes : sélection, ajout, conversion de type et valeurs manquantes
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

Test(cuddle_columns, select_drop_with_column)
{
    dataframe_t *df = load();
    const char *keep[2] = {"city", "age"};
    const char *gone[2] = {"name", "ok"};
    dataframe_t *s = df_select(df, keep, 2);
    dataframe_t *d = df_drop(df, gone, 2);
    double v[5] = {1, 2, NAN, 4, 5};
    uint64_t n = 5;
    tensor_t *t = tensor_from_data(v, sizeof(v), 1, &n, DT_FLOAT64);
    dataframe_t *w = df_with_column(df, "extra", t);
    dataframe_t *r = df_with_column(df, "age", t);

    cr_assert_eq(s->ncols, 2);
    cr_assert_str_eq(s->cols[0].name, "city");
    cr_assert_eq(d->ncols, 3);
    cr_assert_eq(w->ncols, 6);
    cr_assert_float_eq(at(w, 4, "extra"), 5, 0);
    cr_assert(df_is_null(w, 2, "extra"));
    cr_assert_eq(r->ncols, 5);
    cr_assert_eq(r->cols[1].type, DT_FLOAT64);
    cr_assert_null(df_select(df, (const char *[]){"nope"}, 1));
    cr_assert_null(df_drop(df, (const char *[]){"nope"}, 1));
    n = 2;
    tensor_release(t);
    t = tensor_from_data(v, 2 * sizeof(double), 1, &n, DT_FLOAT64);
    cr_assert_null(df_with_column(df, "bad", t));
    cr_assert_not_null(strstr(last_error(), "one value per row"));
    tensor_release(t);
    df_free(s); df_free(d); df_free(w); df_free(r); df_free(df);
}

static double doubled(double x)
{
    return x * 2.0;
}

Test(cuddle_columns, astype_and_apply)
{
    dataframe_t *df = load();
    dataframe_t *f = df_astype(df, "age", DT_FLOAT64);
    dataframe_t *s = df_astype(df, "age", COL_STRING);
    dataframe_t *b = df_astype(s, "age", DT_INT64);
    dataframe_t *a = df_apply(df, "score", doubled);

    cr_assert_eq(f->cols[1].type, DT_FLOAT64);
    cr_assert_float_eq(at(f, 0, "age"), 31, 0);
    cr_assert(df_is_null(f, 3, "age"));
    cr_assert_str_eq(df_get_string(s, 2, "age"), "47");
    cr_assert_eq(b->cols[1].type, DT_INT64);
    cr_assert_float_eq(at(a, 2, "score"), 36.5, 0);
    cr_assert(df_is_null(a, 1, "score"));
    cr_assert_null(df_astype(df, "name", DT_INT64));
    cr_assert_not_null(strstr(last_error(), "not a number"));
    cr_assert_null(df_apply(df, "name", doubled));
    cr_assert_null(df_apply(df, "age", NULL));
    df_free(f); df_free(s); df_free(b); df_free(a); df_free(df);
}

Test(cuddle_columns, dropna_and_fillna)
{
    dataframe_t *df = load();
    dataframe_t *d = df_dropna(df);
    dataframe_t *f = df_fillna_num(df, "score", 0.0);
    dataframe_t *g = df_astype(df, "age", COL_STRING);
    dataframe_t *h = df_fillna_str(g, "age", "?");

    cr_assert_eq(d->nrows, 3);
    cr_assert_not(df_is_null(f, 1, "score"));
    cr_assert_float_eq(at(f, 1, "score"), 0.0, 0);
    cr_assert_str_eq(df_get_string(h, 3, "age"), "?");
    cr_assert_null(df_fillna_num(df, "name", 0));
    cr_assert_null(df_fillna_str(df, "age", "x"));
    df_free(d); df_free(f); df_free(g); df_free(h); df_free(df);
}
