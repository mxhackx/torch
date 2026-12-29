/* Bench dot : tensor_dot sur deux vecteurs de n éléments. Usage : ./bench n [f64] */
#define _POSIX_C_SOURCE 200809L
#include <inttypes.h>
#include <stdlib.h>
#include <time.h>
#include "main.h"

int main(int argc, char **argv)
{
    const uint64_t n = argc > 1 ? strtoull(argv[1], NULL, 10) : 1000000;
    const int f64 = argc > 2 && argv[2][0] == 'f';
    const size_t sz = f64 ? sizeof(double) : sizeof(int32_t);
    void *da = malloc(n * sz);
    void *db = malloc(n * sz);
    tensor_t *a, *b, *c;
    struct timespec t0, t1;
    int64_t sum;

    if (!da || !db)
        return 1;
    for (uint64_t k = 0; k < n; k++) {
        int32_t x = (int32_t)((k * 31) % 11) - 5;
        int32_t y = (int32_t)((k * 7 + 3) % 11) - 5;

        if (f64) {
            ((double *)da)[k] = x;
            ((double *)db)[k] = y;
        } else {
            ((int32_t *)da)[k] = x;
            ((int32_t *)db)[k] = y;
        }
    }
    a = tensor_from_data(da, n * sz, 1, &n, f64 ? DT_FLOAT64 : DT_INT32);
    b = tensor_from_data(db, n * sz, 1, &n, f64 ? DT_FLOAT64 : DT_INT32);
    if (!a || !b) {
        fprintf(stderr, "%s\n", last_error());
        return 1;
    }
    clock_gettime(CLOCK_MONOTONIC, &t0);
    c = tensor_dot(a, b);
    clock_gettime(CLOCK_MONOTONIC, &t1);
    if (!c) {
        fprintf(stderr, "%s\n", last_error());
        return 1;
    }
    sum = f64 ? (int64_t)*(const double *)tensor_const_data(c)
              : *(const int32_t *)tensor_const_data(c);
    printf("ms=%.3f checksum=%" PRId64 "\n",
        (t1.tv_sec - t0.tv_sec) * 1e3 + (t1.tv_nsec - t0.tv_nsec) / 1e6, sum);
    tensor_release(a);
    tensor_release(b);
    tensor_release(c);
    free(da);
    free(db);
    return 0;
}
