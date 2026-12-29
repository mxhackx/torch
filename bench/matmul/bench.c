/* Bench matmul : tensor_matmul sur deux matrices n x n. Usage : ./bench n [f64] */
#define _POSIX_C_SOURCE 200809L
#include <inttypes.h>
#include <stdlib.h>
#include <time.h>
#include "main.h"

int main(int argc, char **argv)
{
    const uint64_t n = argc > 1 ? strtoull(argv[1], NULL, 10) : 200;
    const uint64_t shape[2] = {n, n};
    const int f64 = argc > 2 && argv[2][0] == 'f';
    const size_t sz = f64 ? sizeof(double) : sizeof(int32_t);
    void *da = malloc(n * n * sz);
    void *db = malloc(n * n * sz);
    tensor_t *a, *b, *c;
    struct timespec t0, t1;
    int64_t sum = 0;

    if (!da || !db)
        return 1;
    for (uint64_t i = 0; i < n; i++)
        for (uint64_t j = 0; j < n; j++) {
            int32_t x = (int32_t)((i * 31 + j * 17) % 11) - 5;
            int32_t y = (int32_t)((i * 7 + j * 13) % 11) - 5;

            if (f64) {
                ((double *)da)[i * n + j] = x;
                ((double *)db)[i * n + j] = y;
            } else {
                ((int32_t *)da)[i * n + j] = x;
                ((int32_t *)db)[i * n + j] = y;
            }
        }
    a = tensor_from_data(da, n * n * sz, 2, shape, f64 ? DT_FLOAT64 : DT_INT32);
    b = tensor_from_data(db, n * n * sz, 2, shape, f64 ? DT_FLOAT64 : DT_INT32);
    if (!a || !b) {
        fprintf(stderr, "%s\n", last_error());
        return 1;
    }
    clock_gettime(CLOCK_MONOTONIC, &t0);
    c = tensor_matmul(a, b);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    if (!c) {
        fprintf(stderr, "%s\n", last_error());
        return 1;
    }
    for (uint64_t i = 0; i < n; i++)
        for (uint64_t j = 0; j < n; j++) {
            int32_t vi = 0;
            double vf = 0;
            const int64_t idx[2] = {(int64_t)i, (int64_t)j};
            if (!tensor_get(c, idx, 2, f64 ? (void *)&vf : (void *)&vi)) {
                fprintf(stderr, "%s\n", last_error());
                return 1;
            }
            sum += f64 ? (int64_t)vf : vi;
        }
    printf("ms=%.3f checksum=%" PRId64 "\n",
        (t1.tv_sec - t0.tv_sec) * 1e3 + (t1.tv_nsec - t0.tv_nsec) / 1e6, sum);
    tensor_release(a);
    tensor_release(b);
    tensor_release(c);
    free(da);
    free(db);
    return 0;
}
