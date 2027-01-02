/* Mesure le temps des opérations sur 1 000 000 de lignes : make bench && ./bench/bench */
#include <time.h>
#include "src/cuddle/include/main.h"

static double now(void)
{
    struct timespec t;

    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

#define TIME(label, expr) do { double t0 = now(); expr; printf("%-14s %8.1f ms\n", label, (now() - t0) * 1e3); } while (0)

int main(void)
{
    const size_t n = 1000000;
    FILE *f = fopen("/tmp/cuddle_bench.csv", "w");
    dataframe_t *df;
    dataframe_t *r;
    const char *vals[1] = {"value"};
    tensor_t *m;
    tensor_t *t;

    fputs("id,value,key\n", f);
    for (size_t i = 0; i < n; i++)
        fprintf(f, "%zu,%.4f,k%zu\n", i, (double)((i * 7919) % 10007) / 3.0, i % 100);
    fclose(f);
    TIME("read_csv", df = df_read_csv("/tmp/cuddle_bench.csv", ','));
    TIME("where+filter", (m = df_where_num(df, "value", DF_GT, 1000.0), r = df_filter(df, m)));
    df_free(r); tensor_release(m);
    TIME("sort (float)", r = df_sort(df, "value", true));
    df_free(r);
    TIME("sort (string)", r = df_sort(df, "key", true));
    df_free(r);
    TIME("groupby mean", r = df_groupby(df, "key", vals, 1, AGG_MEAN));
    df_free(r);
    TIME("describe", r = df_describe(df));
    df_free(r);
    TIME("to_tensor", t = df_to_tensor(df, NULL, 0, DT_FLOAT64));
    tensor_release(t);
    TIME("write_csv", df_write_csv(df, "/tmp/cuddle_bench_out.csv", ','));
    TIME("copy", r = df_copy(df));
    df_free(r);
    df_free(df);
    return 0;
}
