/*
** EPITECH PROJECT, 2026
** tensor_backend
** File description:
** cuddle unit tests: lignes : head, tail, filtre, masques et tri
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

Test(cuddle_rows, head_tail_filter)
{
    dataframe_t *df = load();
    dataframe_t *h = df_head(df, 2);
    dataframe_t *t = df_tail(df, 2);
    dataframe_t *all = df_head(df, 99);
    tensor_t *m = df_where_num(df, "age", DF_GT, 26);
    tensor_t *c = df_where_str(df, "city", DF_EQ, "Paris");
    tensor_t *both = df_mask_and(m, c);
    tensor_t *any = df_mask_or(m, c);
    tensor_t *no = df_mask_not(c);
    dataframe_t *f = df_filter(df, both);

    cr_assert_eq(h->nrows, 2);
    cr_assert_str_eq(df_get_string(h, 1, "name"), "Bob");
    cr_assert_str_eq(df_get_string(t, 0, "name"), "Eve");
    cr_assert_eq(all->nrows, 5);
    cr_assert_eq(f->nrows, 2);
    cr_assert_str_eq(df_get_string(f, 1, "name"), "Doe, Jane");
    cr_assert_eq(((uint8_t *)tensor_data(any))[3], 0);
    cr_assert_eq(((uint8_t *)tensor_data(no))[1], 1);
    df_free(h); df_free(t); df_free(all); df_free(f); df_free(df);
    tensor_release(m); tensor_release(c); tensor_release(both); tensor_release(any);
    tensor_release(no);
}

Test(cuddle_rows, where_errors)
{
    dataframe_t *df = load();
    double one[1] = {1};
    uint64_t n = 1;
    tensor_t *short_mask = tensor_from_data(one, sizeof(one), 1, &n, DT_FLOAT64);

    cr_assert_null(df_where_num(df, "name", DF_EQ, 1));
    cr_assert_not_null(strstr(last_error(), "df_where_str"));
    cr_assert_null(df_where_str(df, "age", DF_EQ, "x"));
    cr_assert_null(df_where_num(df, "nope", DF_EQ, 1));
    cr_assert_null(df_filter(df, short_mask));
    cr_assert_not_null(strstr(last_error(), "bool tensor"));
    cr_assert_null(df_mask_and(short_mask, short_mask));
    tensor_release(short_mask);
    df_free(df);
}

Test(cuddle_rows, sort_is_stable_with_missing_last)
{
    dataframe_t *df = load();
    dataframe_t *asc = df_sort(df, "age", true);
    dataframe_t *desc = df_sort(df, "age", false);
    dataframe_t *names = df_sort(df, "name", true);

    cr_assert_str_eq(df_get_string(asc, 0, "name"), "Bob");
    cr_assert_str_eq(df_get_string(asc, 1, "name"), "Zed");
    cr_assert_str_eq(df_get_string(asc, 4, "name"), "Eve");
    cr_assert_str_eq(df_get_string(desc, 0, "name"), "Doe, Jane");
    cr_assert_str_eq(df_get_string(desc, 2, "name"), "Bob");
    cr_assert_str_eq(df_get_string(desc, 4, "name"), "Eve");
    cr_assert_str_eq(df_get_string(names, 0, "name"), "Ana");
    cr_assert_null(df_sort(df, "nope", true));
    df_free(asc); df_free(desc); df_free(names); df_free(df);
}

Test(cuddle_rows, fast_path_is_stable_and_handles_big_integers)
{
    double v[6] = {3, 1, 2, 1, 3, 2};
    int64_t big[4] = {(1LL << 60) + 1, (1LL << 60), (1LL << 60) + 2, 5};
    uint64_t n = 6;
    uint64_t m = 4;
    tensor_t *t = tensor_from_data(v, sizeof(v), 1, &n, DT_FLOAT64);
    tensor_t *b = tensor_from_data(big, sizeof(big), 1, &m, DT_INT64);
    dataframe_t *df = df_from_tensor(t, (const char *[]){"v"});
    dataframe_t *asc = df_sort(df, "v", true);
    dataframe_t *desc = df_sort(df, "v", false);
    dataframe_t *bd = df_from_tensor(b, (const char *[]){"b"});
    dataframe_t *bs = df_sort(bd, "b", true);
    int64_t x;

    cr_assert_float_eq(at(asc, 0, "v"), 1, 0);
    cr_assert_float_eq(at(asc, 5, "v"), 3, 0);
    cr_assert_float_eq(at(desc, 0, "v"), 3, 0);
    cr_assert_float_eq(at(desc, 5, "v"), 1, 0);
    cr_assert(df_get_int(bs, 0, "b", &x));
    cr_assert_eq(x, 5);
    cr_assert(df_get_int(bs, 1, "b", &x));
    cr_assert_eq(x, 1LL << 60);
    cr_assert(df_get_int(bs, 3, "b", &x));
    cr_assert_eq(x, (1LL << 60) + 2);
    tensor_release(t); tensor_release(b);
    df_free(df); df_free(asc); df_free(desc); df_free(bd); df_free(bs);
}
