/*
** EPITECH PROJECT, 2026
** tensor_backend
** File description:
** activation unit tests
*/
#include "main.h"
#include "../../src/activation/include/proto.h"
#include <criterion/criterion.h>
#include <math.h>
#include <string.h>

#define DATA(t) ((double *)tensor_data((tensor_t *)(t)))
#define N 6

typedef tensor_t *(*fn_t)(const tensor_t *);

static const double X[6] = {-3, -1.2, -0.40000000000000002, 0.29999999999999999, 1.7, 4};
static const double V_IDENTITY[6] = {-3, -1.2, -0.40000000000000002, 0.29999999999999999, 1.7, 4};
static const double D_IDENTITY[6] = {1, 1, 1, 1, 1, 1};
static const double V_RELU[6] = {0, 0, 0, 0.29999999999999999, 1.7, 4};
static const double D_RELU[6] = {0, 0, 0, 1, 1, 1};
static const double V_SIGMOID[6] = {0.047425873177566781, 0.23147521650098238, 0.401312339887548, 0.57444251681165903, 0.84553473491646525, 0.98201379003790845};
static const double D_SIGMOID[6] = {0.045176659730912137, 0.17789444064680571, 0.24026074574152914, 0.24445831169074586, 0.13060574696620808, 0.017662706213291107};
static const double V_TANH[6] = {-0.99505475368673046, -0.83365460701215521, -0.3799489622552249, 0.2913126124515909, 0.93540907060309897, 0.99932929973906703};
static const double D_TANH[6] = {0.0098660371654402113, 0.30501999620740905, 0.85563878608117772, 0.91513696182662918, 0.1250098706334466, 0.0013409506830258655};
static const double V_GELU[6] = {-0.0040496940948903104, -0.13808360426604999, -0.13783130335587032, 0.18537342665668577, 1.6242387133104768, 3.9998733150326675};
static const double D_GELU[6] = {-0.011945647204183918, -0.11795359575814723, 0.19727020226834646, 0.73232776682710976, 1.1153179687821648, 1.0005036496612265};
static const double V_LEAKY[6] = {-0.30000000000000004, -0.12, -0.040000000000000008, 0.29999999999999999, 1.7, 4};
static const double D_LEAKY[6] = {0.10000000000000001, 0.10000000000000001, 0.10000000000000001, 1, 1, 1};
static const double V_ELU[6] = {-0.47510646581606802, -0.3494028940438989, -0.16483997698218034, 0.29999999999999999, 1.7, 4};
static const double D_ELU[6] = {0.024893534183931972, 0.15059710595610107, 0.33516002301781966, 1, 1, 1};

static tensor_t *make(const double *data, uint8_t ndim, const uint64_t *shape)
{
    size_t n = 1;
    tensor_t *t;

    for (uint8_t i = 0; i < ndim; i++)
        n *= shape[i];
    t = tensor_from_data(data, n * sizeof(double), ndim, shape, DT_FLOAT64);
    cr_assert_not_null(t, "%s", last_error());
    return t;
}

static tensor_t *vec(const double *data, uint64_t n)
{
    return make(data, 1, &n);
}

static void expect_error(const void *result, const char *fragment)
{
    cr_assert_null(result, "an error was expected");
    cr_assert_not_null(strstr(last_error(), fragment), "'%s' not in '%s'", fragment, last_error());
}

static tensor_t *leaky(const tensor_t *x) { return activation_leaky_relu(x, 0.1); }
static tensor_t *leaky_grad(const tensor_t *x) { return activation_leaky_relu_grad(x, 0.1); }
static tensor_t *elu(const tensor_t *x) { return activation_elu(x, 0.5); }
static tensor_t *elu_grad(const tensor_t *x) { return activation_elu_grad(x, 0.5); }

typedef struct {
    const char *name;
    fn_t value;
    fn_t grad;
    const double *expected;
    const double *derivative;
} case_t;

static const case_t CASES[] = {
    {"identity", activation_identity, activation_identity_grad, V_IDENTITY, D_IDENTITY},
    {"relu", activation_relu, activation_relu_grad, V_RELU, D_RELU},
    {"sigmoid", activation_sigmoid, activation_sigmoid_grad, V_SIGMOID, D_SIGMOID},
    {"tanh", activation_tanh, activation_tanh_grad, V_TANH, D_TANH},
    {"gelu", activation_gelu, activation_gelu_grad, V_GELU, D_GELU},
    {"leaky_relu", leaky, leaky_grad, V_LEAKY, D_LEAKY},
    {"elu", elu, elu_grad, V_ELU, D_ELU},
};

Test(activation_elementwise, values_and_derivatives_match_the_reference)
{
    tensor_t *x = vec(X, N);

    for (size_t c = 0; c < sizeof(CASES) / sizeof(CASES[0]); c++){
        tensor_t *v = CASES[c].value(x);
        tensor_t *d = CASES[c].grad(x);

        cr_assert_not_null(v, "%s: %s", CASES[c].name, last_error());
        cr_assert_not_null(d, "%s: %s", CASES[c].name, last_error());
        for (size_t i = 0; i < N; i++){
            cr_assert_float_eq(DATA(v)[i], CASES[c].expected[i], 1e-12, "%s value[%zu]", CASES[c].name, i);
            cr_assert_float_eq(DATA(d)[i], CASES[c].derivative[i], 1e-12, "%s grad[%zu]", CASES[c].name, i);
        }
        tensor_release(v);
        tensor_release(d);
    }
    tensor_release(x);
}

Test(activation_elementwise, derivatives_match_the_finite_differences)
{
    const double h = 1e-6;
    tensor_t *x = vec(X, N);

    for (size_t c = 0; c < sizeof(CASES) / sizeof(CASES[0]); c++){
        tensor_t *d = CASES[c].grad(x);

        for (size_t i = 0; i < N; i++){
            double up[N];
            double dn[N];
            tensor_t *tu;
            tensor_t *td;
            tensor_t *vu;
            tensor_t *vd;

            memcpy(up, X, sizeof(up));
            memcpy(dn, X, sizeof(dn));
            up[i] += h;
            dn[i] -= h;
            tu = vec(up, N);
            td = vec(dn, N);
            vu = CASES[c].value(tu);
            vd = CASES[c].value(td);
            cr_assert_float_eq(DATA(d)[i], (DATA(vu)[i] - DATA(vd)[i]) / (2.0 * h), 1e-6,
                               "%s at %g", CASES[c].name, X[i]);
            tensor_release(tu);
            tensor_release(td);
            tensor_release(vu);
            tensor_release(vd);
        }
        tensor_release(d);
    }
    tensor_release(x);
}

Test(activation_elementwise, the_shape_is_kept_for_any_rank)
{
    uint64_t shape[3] = {2, 1, 3};
    tensor_t *x = make(X, 3, shape);
    tensor_t *y = activation_relu(x);

    cr_assert_not_null(y, "%s", last_error());
    cr_assert_eq(tensor_ndim(y), 3);
    cr_assert_eq(tensor_shape(y)[0], 2);
    cr_assert_eq(tensor_shape(y)[1], 1);
    cr_assert_eq(tensor_shape(y)[2], 3);
    tensor_release(x);
    tensor_release(y);
}

Test(activation_elementwise, a_rank_zero_tensor_is_accepted)
{
    const double v = -2.0;
    tensor_t *x = make(&v, 0, NULL);
    tensor_t *y = activation_tanh(x);

    cr_assert_not_null(y, "%s", last_error());
    cr_assert_eq(tensor_ndim(y), 0);
    cr_assert_float_eq(DATA(y)[0], tanh(-2.0), 1e-12);
    tensor_release(x);
    tensor_release(y);
}

Test(activation_elementwise, sigmoid_and_tanh_do_not_overflow)
{
    const double big[4] = {1000.0, -1000.0, 745.0, -745.0};
    tensor_t *x = vec(big, 4);
    tensor_t *s = activation_sigmoid(x);
    tensor_t *ds = activation_sigmoid_grad(x);
    tensor_t *t = activation_tanh(x);

    cr_assert_eq(DATA(s)[0], 1.0);
    cr_assert_eq(DATA(s)[1], 0.0);
    cr_assert_eq(DATA(ds)[0], 0.0);
    cr_assert_eq(DATA(ds)[1], 0.0);
    cr_assert_eq(DATA(t)[0], 1.0);
    cr_assert_eq(DATA(t)[1], -1.0);
    tensor_release(x);
    tensor_release(s);
    tensor_release(ds);
    tensor_release(t);
}

Test(activation_elementwise, the_derivative_at_zero_follows_the_reference)
{
    const double zero[1] = {0.0};
    tensor_t *x = vec(zero, 1);
    tensor_t *relu = activation_relu_grad(x);
    tensor_t *leak = activation_leaky_relu_grad(x, 0.3);
    tensor_t *e = activation_elu_grad(x, 0.3);

    cr_assert_eq(DATA(relu)[0], 0.0);
    cr_assert_eq(DATA(leak)[0], 1.0);
    cr_assert_eq(DATA(e)[0], 1.0);
    tensor_release(x);
    tensor_release(relu);
    tensor_release(leak);
    tensor_release(e);
}

Test(activation_elementwise, float32_in_gives_float32_out_and_integers_give_float64)
{
    const float f[2] = {-1.0f, 2.0f};
    const int64_t i[2] = {-1, 2};
    uint64_t n = 2;
    tensor_t *xf = tensor_from_data(f, sizeof(f), 1, &n, DT_FLOAT32);
    tensor_t *xi = tensor_from_data(i, sizeof(i), 1, &n, DT_INT64);
    tensor_t *yf = activation_sigmoid(xf);
    tensor_t *yi = activation_sigmoid(xi);
    float v = 0.0f;

    cr_assert_eq(tensor_dtype(yf), DT_FLOAT32);
    cr_assert_eq(tensor_dtype(yi), DT_FLOAT64);
    cr_assert(tensor_get(yf, (int64_t[1]){1}, 1, &v));
    cr_assert_float_eq(v, 1.0 / (1.0 + exp(-2.0)), 1e-6);
    tensor_release(xf);
    tensor_release(xi);
    tensor_release(yf);
    tensor_release(yi);
}

Test(activation_elementwise, a_transposed_view_is_read_in_logical_order)
{
    const double m[6] = {1.0, -2.0, 3.0, -4.0, 5.0, -6.0};
    uint64_t shape[2] = {2, 3};
    tensor_t *x = make(m, 2, shape);
    tensor_t *t = tensor_transpose(x, 0, 1);
    tensor_t *y = activation_relu(t);

    cr_assert_not_null(y, "%s", last_error());
    cr_assert_eq(tensor_shape(y)[0], 3);
    cr_assert_eq(DATA(y)[0], 1.0);
    cr_assert_eq(DATA(y)[1], 0.0);
    cr_assert_eq(DATA(y)[2], 0.0);
    cr_assert_eq(DATA(y)[3], 5.0);
    cr_assert_eq(DATA(y)[4], 3.0);
    cr_assert_eq(DATA(y)[5], 0.0);
    tensor_release(x);
    tensor_release(t);
    tensor_release(y);
}

Test(activation_elementwise, invalid_inputs_are_refused_with_a_clear_message)
{
    const double e = 0.0;
    uint64_t zero = 0;
    tensor_t *x = vec(X, N);
    tensor_t *empty = tensor_from_data(&e, 0, 1, &zero, DT_FLOAT64);

    expect_error(activation_relu(NULL), "activation_relu");
    expect_error(activation_relu_grad(empty), "activation_relu_grad: x must not be empty");
    expect_error(activation_leaky_relu(x, NAN), "activation_leaky_relu: alpha must be finite");
    expect_error(activation_leaky_relu_grad(x, INFINITY), "activation_leaky_relu_grad: alpha");
    expect_error(activation_elu(x, INFINITY), "activation_elu: alpha must be finite");
    tensor_release(x);
    tensor_release(empty);
}

/* ------------------------------ softmax ------------------------------ */

static const double ROWS[6] = {1.0, 2.0, 3.0, -1.0, 0.5, 0.0};
static const double UP[6] = {0.3, -0.2, 0.7, 1.0, -0.5, 0.25};

static tensor_t *rows(const double *d)
{
    return make(d, 2, (uint64_t[2]){2, 3});
}

Test(activation_softmax, rows_sum_to_one_and_match_the_reference)
{
    tensor_t *x = rows(ROWS);
    tensor_t *y = activation_softmax(x);
    double sum;

    cr_assert_not_null(y, "%s", last_error());
    for (size_t r = 0; r < 2; r++){
        sum = 0.0;
        for (size_t c = 0; c < 3; c++)
            sum += exp(ROWS[r * 3 + c]);
        for (size_t c = 0; c < 3; c++)
            cr_assert_float_eq(DATA(y)[r * 3 + c], exp(ROWS[r * 3 + c]) / sum, 1e-12);
    }
    tensor_release(x);
    tensor_release(y);
}

Test(activation_softmax, is_stable_for_huge_values)
{
    const double big[3] = {1000.0, 1000.0, -1000.0};
    tensor_t *x = vec(big, 3);
    tensor_t *y = activation_softmax(x);
    tensor_t *l = activation_log_softmax(x);

    cr_assert_float_eq(DATA(y)[0], 0.5, 1e-12);
    cr_assert_float_eq(DATA(y)[2], 0.0, 1e-12);
    cr_assert_float_eq(DATA(l)[0], -log(2.0), 1e-12);
    cr_assert_float_eq(DATA(l)[2], -2000.0 - log(2.0), 1e-9);
    tensor_release(x);
    tensor_release(y);
    tensor_release(l);
}

Test(activation_softmax, log_softmax_is_the_log_of_softmax)
{
    tensor_t *x = rows(ROWS);
    tensor_t *s = activation_softmax(x);
    tensor_t *l = activation_log_softmax(x);

    for (size_t i = 0; i < 6; i++)
        cr_assert_float_eq(DATA(l)[i], log(DATA(s)[i]), 1e-12);
    tensor_release(x);
    tensor_release(s);
    tensor_release(l);
}

/* Compare le produit jacobienne-vecteur à la différence finie de somme(upstream * f(x)). */
static void check_vjp(const char *name, fn_t value, tensor_t *(*grad)(const tensor_t *, const tensor_t *))
{
    const double h = 1e-6;
    tensor_t *x = rows(ROWS);
    tensor_t *up = rows(UP);
    tensor_t *g = grad(x, up);

    cr_assert_not_null(g, "%s: %s", name, last_error());
    cr_assert_eq(tensor_numel(g), 6);
    for (size_t i = 0; i < 6; i++){
        double a[6];
        double b[6];
        double fa = 0.0;
        double fb = 0.0;
        tensor_t *ta;
        tensor_t *tb;
        tensor_t *va;
        tensor_t *vb;

        memcpy(a, ROWS, sizeof(a));
        memcpy(b, ROWS, sizeof(b));
        a[i] += h;
        b[i] -= h;
        ta = rows(a);
        tb = rows(b);
        va = value(ta);
        vb = value(tb);
        for (size_t k = 0; k < 6; k++){
            fa += UP[k] * DATA(va)[k];
            fb += UP[k] * DATA(vb)[k];
        }
        cr_assert_float_eq(DATA(g)[i], (fa - fb) / (2.0 * h), 1e-6, "%s element %zu", name, i);
        tensor_release(ta);
        tensor_release(tb);
        tensor_release(va);
        tensor_release(vb);
    }
    tensor_release(x);
    tensor_release(up);
    tensor_release(g);
}

Test(activation_softmax, the_jacobian_vector_products_match_the_finite_differences)
{
    check_vjp("softmax", activation_softmax, activation_softmax_grad);
    check_vjp("log_softmax", activation_log_softmax, activation_log_softmax_grad);
}

Test(activation_softmax, the_product_with_a_one_hot_gives_a_jacobian_column)
{
    const double e[3] = {0.0, 1.0, 0.0};
    const double v[3] = {1.0, 2.0, 3.0};
    tensor_t *x = vec(v, 3);
    tensor_t *up = vec(e, 3);
    tensor_t *s = activation_softmax(x);
    tensor_t *g = activation_softmax_grad(x, up);

    for (size_t j = 0; j < 3; j++)
        cr_assert_float_eq(DATA(g)[j], j == 1 ? DATA(s)[1] * (1.0 - DATA(s)[1])
                                              : -DATA(s)[1] * DATA(s)[j], 1e-12);
    tensor_release(x);
    tensor_release(up);
    tensor_release(s);
    tensor_release(g);
}

Test(activation_softmax, a_rank_one_tensor_is_a_single_row)
{
    tensor_t *x = vec(ROWS, 3);
    tensor_t *y = activation_softmax(x);

    cr_assert_not_null(y, "%s", last_error());
    cr_assert_float_eq(DATA(y)[0] + DATA(y)[1] + DATA(y)[2], 1.0, 1e-12);
    tensor_release(x);
    tensor_release(y);
}

Test(activation_softmax, invalid_inputs_are_refused_with_a_clear_message)
{
    const double bad[3] = {1.0, NAN, 2.0};
    const double inf[3] = {1.0, INFINITY, 2.0};
    const double s = 1.0;
    tensor_t *x = rows(ROWS);
    tensor_t *short_up = vec(UP, 3);
    tensor_t *nan = vec(bad, 3);
    tensor_t *infinite = vec(inf, 3);
    tensor_t *scalar = make(&s, 0, NULL);

    expect_error(activation_softmax(NULL), "activation_softmax");
    expect_error(activation_softmax(nan), "activation_softmax: x must be finite");
    expect_error(activation_log_softmax(infinite), "activation_log_softmax: x must be finite");
    expect_error(activation_softmax(scalar), "activation_softmax: x must have at least one dimension");
    expect_error(activation_softmax_grad(x, short_up), "activation_softmax_grad: upstream must have the shape of x");
    expect_error(activation_softmax_grad(x, NULL), "activation_softmax_grad: upstream must not be NULL");
    expect_error(activation_log_softmax_grad(x, NULL), "activation_log_softmax_grad: upstream");
    tensor_release(x);
    tensor_release(short_up);
    tensor_release(nan);
    tensor_release(infinite);
    tensor_release(scalar);
}
