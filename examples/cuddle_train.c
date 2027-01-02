/*
** Exemple : du CSV à une régression linéaire entraînée avec l'autograd de frost.
**   make -C api && gcc -std=c11 -Iapi/include -Iapi examples/cuddle_train.c \
**       -Lapi -lfrost -lm -Wl,-rpath,$PWD/api -o examples/cuddle_train && ./examples/cuddle_train
*/
#include "src/cuddle/include/main.h"
#include "src/autograd/include/proto.h"
#include "src/loss/include/struct.h"

/* Écrit un jeu de données y = 3 a - 2 b + 1 avec quelques valeurs manquantes */
static void write_data(const char *path)
{
    FILE *f = fopen(path, "w");

    fputs("a,b,y,label\n", f);
    for (int i = 0; i < 40; i++){
        double a = (i % 8) * 0.5;
        double b = (i % 5) - 2.0;

        if (i % 13 == 0)
            fprintf(f, ",%g,,missing\n", b);
        else
            fprintf(f, "%g,%g,%g,row%d\n", a, b, 3 * a - 2 * b + 1, i);
    }
    fclose(f);
}

int main(void)
{
    dataframe_t *raw;
    dataframe_t *clean;
    dataframe_t *withbias;
    tensor_t *x = NULL;
    tensor_t *y = NULL;
    tensor_t *w0;
    uint64_t wshape[2];
    autograd_node_t *w;
    autograd_node_t *xn;
    autograd_node_t *yn;
    autograd_node_t *loss = NULL;

    write_data("/tmp/cuddle_example.csv");
    raw = df_read_csv("/tmp/cuddle_example.csv", ',');
    df_info(raw);
    clean = raw ? df_dropna(raw) : NULL;
    if (!clean){
        fprintf(stderr, "%s\n", last_error());
        return 1;
    }
    /* une colonne de 1 pour le biais, puis X (n, 3) et y (n) */
    uint64_t n = clean->nrows;
    tensor_t *ones = tensor_ones(1, &n, DT_FLOAT64);
    withbias = df_with_column(clean, "bias", ones);
    if (!withbias || !df_split_xy(withbias, "y", &x, DT_FLOAT64, &y, DT_FLOAT64)){
        fprintf(stderr, "%s\n", last_error());
        return 1;
    }
    wshape[0] = tensor_shape(x)[1];
    wshape[1] = 1;
    w0 = tensor_zeros(2, wshape, DT_FLOAT64);
    tensor_t *y2 = tensor_reshape(y, 2, (const int64_t[]){(int64_t)n, 1});
    w = autograd_leaf(w0, true);
    xn = autograd_leaf(x, false);
    yn = autograd_leaf(y2, false);
    for (int step = 0; step < 2000; step++){
        autograd_zero_grad(w);
        loss = autograd_loss_mse(autograd_matmul(xn, w), yn, REDUCE_MEAN);
        autograd_backward(loss);
        for (size_t i = 0; i < tensor_numel(w0); i++)
            ((double *)tensor_data(w0))[i] -= 0.02 * ((double *)tensor_data(autograd_grad(w)))[i];
        if (step % 500 == 0)
            printf("step %4d  loss %.6f\n", step, ((double *)tensor_data(autograd_value(loss)))[0]);
        autograd_release(loss);
    }
    printf("w = (%.4f, %.4f, %.4f) pour (a, b, bias) ; attendu (3, -2, 1)\n",
           ((double *)tensor_data(w0))[0], ((double *)tensor_data(w0))[1],
           ((double *)tensor_data(w0))[2]);
    return 0;
}
