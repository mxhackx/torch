/*
** EPITECH PROJECT, 2026
** tensor_backend
** File description:
** cuddle unit tests: pont avec tensor : conversion vers et depuis un tenseur, dtypes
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

Test(cuddle_tensor, to_tensor_and_back)
{
    dataframe_t *df = load();
    const char *names[2] = {"age", "score"};
    tensor_t *t = df_to_tensor(df, names, 2, DT_FLOAT64);
    tensor_t *all = df_to_tensor(df, NULL, 0, DT_FLOAT64);
    dataframe_t *back;
    double *d;

    cr_assert_not_null(t, "%s", last_error());
    cr_assert_eq(tensor_ndim(t), 2);
    cr_assert_eq(tensor_shape(t)[0], 5);
    cr_assert_eq(tensor_shape(t)[1], 2);
    d = tensor_data(t);
    cr_assert_float_eq(d[0], 31, 0);
    cr_assert(isnan(d[3 * 2]));
    cr_assert(isnan(d[1 * 2 + 1]));
    cr_assert_eq(tensor_shape(all)[1], 3);
    back = df_from_tensor(t, names);
    cr_assert_not_null(back, "%s", last_error());
    cr_assert(df_is_null(back, 3, "age"));
    cr_assert_float_eq(at(back, 2, "score"), 18.25, 0);
    cr_assert_null(df_to_tensor(df, (const char *[]){"name"}, 1, DT_FLOAT64));
    tensor_release(t); tensor_release(all); df_free(back); df_free(df);
}

Test(cuddle_tensor, column_tensor_is_usable_by_torch)
{
    dataframe_t *df = load();
    const tensor_t *age = df_column_tensor(df, "age");
    tensor_t *sum;
    tensor_t *plus;
    int64_t two[5] = {2, 2, 2, 2, 2};
    uint64_t n = 5;
    tensor_t *twos = tensor_from_data(two, sizeof(two), 1, &n, DT_INT64);

    cr_assert_not_null(age);
    plus = tensor_add(age, twos);
    cr_assert_not_null(plus, "%s", last_error());
    sum = tensor_cast(plus, DT_INT64);
    cr_assert_eq(((int64_t *)tensor_data(sum))[0], 33);
    cr_assert_null(df_column_tensor(df, "name"));
    tensor_release(plus); tensor_release(sum); tensor_release(twos); df_free(df);
}

Test(cuddle_tensor, from_tensor_1d_2d_and_errors)
{
    double m[6] = {1, 2, 3, 4, 5, 6};
    uint64_t shape[2] = {3, 2};
    tensor_t *t = tensor_from_data(m, sizeof(m), 2, shape, DT_FLOAT64);
    tensor_t *tt = tensor_transpose(t, 0, 1);
    dataframe_t *df = df_from_tensor(t, NULL);
    dataframe_t *tr = df_from_tensor(tt, NULL);
    uint64_t one = 0;

    cr_assert_not_null(df);
    cr_assert_str_eq(df->cols[1].name, "c1");
    cr_assert_float_eq(at(df, 2, "c1"), 6, 0);
    cr_assert_eq(tr->nrows, 2);
    cr_assert_float_eq(at(tr, 1, "c2"), 6, 0);
    cr_assert_null(df_from_tensor(NULL, NULL));
    (void)one;
    tensor_release(t); tensor_release(tt); df_free(df); df_free(tr);
}

Test(cuddle_tensor, split_xy)
{
    dataframe_t *df = load();
    dataframe_t *clean = df_dropna(df);
    tensor_t *x = NULL;
    tensor_t *y = NULL;

    cr_assert(df_split_xy(clean, "score", &x, DT_FLOAT64, &y, DT_FLOAT64), "%s", last_error());
    cr_assert_eq(tensor_shape(x)[0], 3);
    cr_assert_eq(tensor_shape(x)[1], 2);
    cr_assert_eq(tensor_ndim(y), 1);
    cr_assert_float_eq(((double *)tensor_data(y))[1], 18.25, 0);
    cr_assert_float_eq(((double *)tensor_data(x))[1], 1.0, 0);
    cr_assert_float_eq(((double *)tensor_data(x))[2], 47.0, 0);
    cr_assert_not(df_split_xy(clean, "name", &x, DT_FLOAT64, &y, DT_FLOAT64));
    cr_assert_not(df_split_xy(clean, "nope", &x, DT_FLOAT64, &y, DT_FLOAT64));
    tensor_release(x); tensor_release(y); df_free(clean); df_free(df);
}

Test(cuddle_tensor, every_torch_dtype_is_a_column_type)
{
    dataframe_t *df = load();
    dtype_t all[DT_COUNT] = {DT_BOOL, DT_UINT8, DT_INT32, DT_INT64, DT_FLOAT32, DT_FLOAT64};

    for (int i = 0; i < DT_COUNT; i++){
        dataframe_t *c = df_astype(df, "age", all[i]);

        cr_assert_not_null(c, "%s: %s", column_type_name(all[i]), last_error());
        cr_assert_eq(c->cols[1].type, all[i]);
        cr_assert_eq(tensor_dtype(c->cols[1].values), all[i]);
        cr_assert(df_is_null(c, 3, "age"));
        df_free(c);
    }
    cr_assert_str_eq(column_type_name(DT_FLOAT32), "float32");
    cr_assert_str_eq(column_type_name(COL_STRING), "string");
    df_free(df);
}

Test(cuddle_tensor, int32_and_float32_columns_keep_their_values)
{
    dataframe_t *df = load();
    dataframe_t *i32 = df_astype(df, "age", DT_INT32);
    dataframe_t *f32 = df_astype(df, "score", DT_FLOAT32);
    int64_t v;
    tensor_t *t;

    cr_assert(df_get_int(i32, 2, "age", &v));
    cr_assert_eq(v, 47);
    cr_assert_float_eq(at(f32, 2, "score"), 18.25, 0);
    t = (tensor_t *)df_column_tensor(i32, "age");
    cr_assert_eq(((int32_t *)tensor_data(t))[0], 31);
    cr_assert(df_write_csv(f32, OUT, ','));
    df_free(i32); df_free(f32); df_free(df);
}

Test(cuddle_tensor, tensor_dtype_is_kept_both_ways)
{
    int32_t v[4] = {1, 2, 3, 4};
    uint64_t n = 4;
    tensor_t *t = tensor_from_data(v, sizeof(v), 1, &n, DT_INT32);
    dataframe_t *df = df_from_tensor(t, (const char *[]){"k"});
    dataframe_t *w = df_with_column(df, "k2", t);
    tensor_t *back;
    tensor_t *f32;

    cr_assert_not_null(df, "%s", last_error());
    cr_assert_eq(df->cols[0].type, DT_INT32);
    cr_assert_eq(w->cols[1].type, DT_INT32);
    back = df_to_tensor(df, NULL, 0, DT_INT32);
    cr_assert_not_null(back, "%s", last_error());
    cr_assert_eq(tensor_dtype(back), DT_INT32);
    cr_assert_eq(((int32_t *)tensor_data(back))[3], 4);
    f32 = df_to_tensor(df, NULL, 0, DT_FLOAT32);
    cr_assert_eq(tensor_dtype(f32), DT_FLOAT32);
    cr_assert_float_eq(((float *)tensor_data(f32))[2], 3.0f, 0);
    tensor_release(t); tensor_release(back); tensor_release(f32); df_free(df); df_free(w);
}

Test(cuddle_tensor, missing_values_need_a_float_tensor)
{
    dataframe_t *df = load();
    const char *names[1] = {"age"};
    tensor_t *f = df_to_tensor(df, names, 1, DT_FLOAT32);

    cr_assert_not_null(f);
    cr_assert(isnan(((float *)tensor_data(f))[3]));
    cr_assert_null(df_to_tensor(df, names, 1, DT_INT64));
    cr_assert_not_null(strstr(last_error(), "missing values cannot be stored"));
    cr_assert_null(df_astype(df, "age", (col_type_t)99));
    tensor_release(f); df_free(df);
}

Test(cuddle_tensor, split_xy_chooses_the_dtypes)
{
    dataframe_t *df = load();
    dataframe_t *clean = df_dropna(df);
    tensor_t *x;
    tensor_t *y;

    cr_assert(df_split_xy(clean, "age", &x, DT_FLOAT32, &y, DT_INT64), "%s", last_error());
    cr_assert_eq(tensor_dtype(x), DT_FLOAT32);
    cr_assert_eq(tensor_dtype(y), DT_INT64);
    cr_assert_eq(((int64_t *)tensor_data(y))[1], 47);
    tensor_release(x); tensor_release(y); df_free(clean); df_free(df);
}
