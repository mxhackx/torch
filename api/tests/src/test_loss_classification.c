/*
** EPITECH PROJECT, 2026
** tensor_backend
** File description:
** loss_bce, bce_with_logits, hinge, squared_hinge, exponential, focal, kl_div and cce unit tests
*/
#include "main.h"
#include "../../src/loss/include/proto.h"
#include <criterion/criterion.h>
#include <math.h>
#include <string.h>

#define DATA(t) ((double *)tensor_data((tensor_t *)(t)))

typedef struct {
    const tensor_t *target;
    const tensor_t *weight;
    double a;
    double b;
    reduction_t red;
} ctx_t;

typedef tensor_t *(*fn_t)(const tensor_t *, const ctx_t *);

/* Définit v_<f> (la valeur) et g_<f> (le gradient) avec les mêmes arguments. */
#define PAIR(f, ...)                                                              \
    static tensor_t *v_##f(const tensor_t *p, const ctx_t *x)                    \
    { (void)x; return loss_##f(p, x->target, __VA_ARGS__); }                      \
    static tensor_t *g_##f(const tensor_t *p, const ctx_t *x)                    \
    { (void)x; return loss_##f##_grad(p, x->target, __VA_ARGS__); }

#define PAIR0(f)                                                                  \
    static tensor_t *v_##f(const tensor_t *p, const ctx_t *x)                    \
    { return loss_##f(p, x->target); }                                            \
    static tensor_t *g_##f(const tensor_t *p, const ctx_t *x)                    \
    { return loss_##f##_grad(p, x->target); }

static tensor_t *tensor64(uint8_t ndim, const uint64_t *shape, const double *data)
{
    size_t n = 1;
    tensor_t *t;

    for (uint8_t i = 0; i < ndim; i++)
        n *= shape[i];
    t = tensor_from_data(data, n * sizeof(double), ndim, shape, DT_FLOAT64);
    cr_assert_not_null(t, "%s", last_error());
    return t;
}

static tensor_t *vec64(const double *data, uint64_t n)
{
    return tensor64(1, &n, data);
}

static double scalar_of(const tensor_t *t)
{
    double v = 0;

    cr_assert_not_null(t, "%s", last_error());
    cr_assert_eq(tensor_ndim(t), 0);
    cr_assert(tensor_get(t, NULL, 0, &v), "%s", last_error());
    return v;
}

static double total(const tensor_t *t)
{
    tensor_t *d;
    const double *p;
    double s = 0.0;

    cr_assert_not_null(t, "%s", last_error());
    d = tensor_cast(t, DT_FLOAT64);
    cr_assert_not_null(d, "%s", last_error());
    p = DATA(d);
    for (size_t i = 0; i < tensor_numel(d); i++)
        s += p[i];
    tensor_release(d);
    return s;
}

/* La valeur sans réduction, puis la somme et la moyenne, contre des valeurs de référence. */
static void check_values(const char *name, fn_t fn, ctx_t ctx, const tensor_t *pred,
                         const double *expected, size_t n)
{
    double sum = 0.0;
    tensor_t *r;
    const double *d;

    ctx.red = REDUCTION_NONE;
    r = fn(pred, &ctx);
    cr_assert_not_null(r, "%s: %s", name, last_error());
    cr_assert_eq(tensor_numel(r), n, "%s: %zu terms instead of %zu", name, tensor_numel(r), n);
    d = DATA(r);
    for (size_t i = 0; i < n; i++){
        cr_assert_float_eq(d[i], expected[i], 1e-9, "%s[%zu]: %.12g instead of %.12g",
                           name, i, d[i], expected[i]);
        sum += expected[i];
    }
    tensor_release(r);
    ctx.red = REDUCTION_SUM;
    r = fn(pred, &ctx);
    cr_assert_float_eq(scalar_of(r), sum, 1e-9, "%s sum", name);
    tensor_release(r);
    ctx.red = REDUCTION_MEAN;
    r = fn(pred, &ctx);
    cr_assert_float_eq(scalar_of(r), sum / (double)n, 1e-9, "%s mean", name);
    tensor_release(r);
}

/* Le gradient contre la différence finie (f(x + h) - f(x - h)) / 2h, pour chaque réduction. */
static void check_gradient(const char *name, fn_t value, fn_t grad, ctx_t ctx,
                           const tensor_t *pred)
{
    const double h = 1e-7;
    tensor_t *g;
    tensor_t *up;
    tensor_t *dn;
    tensor_t *fu;
    tensor_t *fd;
    const double *gd;
    double numeric;

    for (int red = 0; red < REDUCTION_COUNT; red++){
        ctx.red = (reduction_t)red;
        g = grad(pred, &ctx);
        cr_assert_not_null(g, "%s: %s", name, last_error());
        cr_assert_eq(tensor_ndim(g), tensor_ndim(pred));
        cr_assert_eq(tensor_numel(g), tensor_numel(pred));
        gd = DATA(g);
        for (size_t i = 0; i < tensor_numel(pred); i++){
            up = tensor_clone(pred);
            dn = tensor_clone(pred);
            DATA(up)[i] += h;
            DATA(dn)[i] -= h;
            fu = value(up, &ctx);
            fd = value(dn, &ctx);
            numeric = (total(fu) - total(fd)) / (2.0 * h);
            cr_assert(fabs(numeric - gd[i]) <= 1e-5 * (1.0 + fabs(numeric)),
                      "%s reduction %d element %zu: numeric %.9g, analytic %.9g",
                      name, red, i, numeric, gd[i]);
            tensor_release(up);
            tensor_release(dn);
            tensor_release(fu);
            tensor_release(fd);
        }
        tensor_release(g);
    }
}

static const double E_BCE[4] = {0.10536051565782628, 0.22314355131420971, 0.51082562376599072, 0.43078291609245423};
static const double E_BCE_WITH_LOGITS[4] = {0.12692801104297249, 0.24100845383299219, 0.47407698418010669, 0.048587351573742062};
static const double E_HINGE[4] = {0, 0, 1.5, 4};
static const double E_SQUARED_HINGE[4] = {0, 0, 2.25, 16};
static const double E_EXPONENTIAL[4] = {0.1353352832366127, 0.27253179303401259, 1.6487212707001282, 20.085536923187668};
static const double E_FOCAL[4] = {0.00026340128914456557, 0.0066943065394262881, 0.020433024950639634, 0.039578180415994223};
static const double E_KL_DIV[2] = {0.029149124536094334, 0.36698458754010022};
static const double E_CCE[2] = {0.92709484939287412, 1.0601317681000455};
static const double P_PROB[4] = {0.90000000000000002, 0.20000000000000001, 0.59999999999999998, 0.34999999999999998};
static const double T_BIN[4] = {1, 0, 1, 0};
static const double P_LOGIT[4] = {2, -1.3, 0.5, -3};
static const double T_SIGN[4] = {1, -1, -1, 1};
static const double P_ROWS[6] = {0.69999999999999996, 0.20000000000000001, 0.10000000000000001, 0.29999999999999999, 0.29999999999999999, 0.40000000000000002};
static const double T_ROWS[6] = {0.59999999999999998, 0.29999999999999999, 0.10000000000000001, 0, 0.5, 0.5};

PAIR(bce, x->red)
PAIR(bce_with_logits, x->red)
PAIR(hinge, x->red)
PAIR(squared_hinge, x->red)
PAIR(exponential, x->red)
PAIR(focal, x->a, x->b, x->red)
PAIR(kl_div, x->red)
PAIR(cce, x->red)

typedef struct {
    const char *name;
    fn_t value;
    fn_t grad;
    double a;
    double b;
    uint8_t ndim;
    uint64_t shape[2];
    const double *pred;
    const double *target;
    const double *expected;
    size_t nexp;
} case_t;

static void run_case(const case_t *c, bool gradient)
{
    tensor_t *pred = tensor64(c->ndim, c->shape, c->pred);
    tensor_t *target = tensor64(c->ndim, c->shape, c->target);
    ctx_t ctx = {target, NULL, c->a, c->b, REDUCTION_NONE};

    if (gradient)
        check_gradient(c->name, c->value, c->grad, ctx, pred);
    else
        check_values(c->name, c->value, ctx, pred, c->expected, c->nexp);
    tensor_release(pred);
    tensor_release(target);
}

static void expect_error(tensor_t *result, const char *fragment)
{
    cr_assert_null(result, "an error was expected");
    cr_assert_not_null(strstr(last_error(), fragment), "'%s' not in '%s'", fragment, last_error());
}

#define V(f, a, b, p, t, e) {#f, v_##f, g_##f, a, b, 1, {4, 0}, p, t, e, 4}
#define R(f, e) {#f, v_##f, g_##f, 0, 0, 2, {2, 3}, P_ROWS, T_ROWS, e, 2}

static const case_t CASES[] = {
    V(bce, 0, 0, P_PROB, T_BIN, E_BCE),
    V(bce_with_logits, 0, 0, P_LOGIT, T_BIN, E_BCE_WITH_LOGITS),
    V(hinge, 0, 0, P_LOGIT, T_SIGN, E_HINGE),
    V(squared_hinge, 0, 0, P_LOGIT, T_SIGN, E_SQUARED_HINGE),
    V(exponential, 0, 0, P_LOGIT, T_SIGN, E_EXPONENTIAL),
    V(focal, 0.25, 2.0, P_PROB, T_BIN, E_FOCAL),
    R(kl_div, E_KL_DIV),
    R(cce, E_CCE),
};

Test(loss_classification, values_match_the_reference_for_every_reduction)
{
    for (size_t i = 0; i < sizeof(CASES) / sizeof(CASES[0]); i++)
        run_case(&CASES[i], false);
}

Test(loss_classification, gradients_match_the_finite_differences)
{
    for (size_t i = 0; i < sizeof(CASES) / sizeof(CASES[0]); i++)
        run_case(&CASES[i], true);
}

Test(loss_classification, bce_of_a_perfect_prediction_is_zero_and_clipped)
{
    const double p[2] = {1.0, 0.0};
    const double t[2] = {1.0, 0.0};
    tensor_t *pred = vec64(p, 2);
    tensor_t *target = vec64(t, 2);
    tensor_t *loss = loss_bce(pred, target, REDUCTION_SUM);

    cr_assert_float_eq(scalar_of(loss), 2.0 * 1e-12, 1e-11);
    tensor_release(pred);
    tensor_release(target);
    tensor_release(loss);
}

Test(loss_classification, bce_with_logits_is_stable_for_huge_logits)
{
    const double p[2] = {1000.0, -1000.0};
    const double t[2] = {0.0, 1.0};
    tensor_t *pred = vec64(p, 2);
    tensor_t *target = vec64(t, 2);
    tensor_t *loss = loss_bce_with_logits(pred, target, REDUCTION_NONE);
    tensor_t *grad = loss_bce_with_logits_grad(pred, target, REDUCTION_NONE);

    cr_assert_float_eq(DATA(loss)[0], 1000.0, 1e-9);
    cr_assert_float_eq(DATA(loss)[1], 1000.0, 1e-9);
    cr_assert_float_eq(DATA(grad)[0], 1.0, 1e-12);
    cr_assert_float_eq(DATA(grad)[1], -1.0, 1e-12);
    tensor_release(pred);
    tensor_release(target);
    tensor_release(loss);
    tensor_release(grad);
}

Test(loss_classification, kl_div_of_identical_distributions_is_zero)
{
    tensor_t *pred = tensor64(2, (uint64_t[2]){2, 3}, P_ROWS);
    tensor_t *loss = loss_kl_div(pred, pred, REDUCTION_SUM);

    cr_assert_float_eq(scalar_of(loss), 0.0, 1e-12);
    tensor_release(pred);
    tensor_release(loss);
}

Test(loss_classification, row_losses_reduce_each_row_before_the_reduction)
{
    tensor_t *pred = tensor64(2, (uint64_t[2]){2, 3}, P_ROWS);
    tensor_t *target = tensor64(2, (uint64_t[2]){2, 3}, T_ROWS);
    tensor_t *none = loss_cce(pred, target, REDUCTION_NONE);

    cr_assert_eq(tensor_ndim(none), 1);
    cr_assert_eq(tensor_numel(none), 2);
    tensor_release(pred);
    tensor_release(target);
    tensor_release(none);
}

Test(loss_classification, invalid_inputs_are_refused_with_a_clear_message)
{
    const double big[2] = {1.5, 0.5};
    const double ok[2] = {0.5, 0.5};
    const double bad_target[2] = {0.5, 2.0};
    tensor_t *b = vec64(big, 2);
    tensor_t *o = vec64(ok, 2);
    tensor_t *bt = vec64(bad_target, 2);

    expect_error(loss_bce(b, o, REDUCTION_MEAN), "loss_bce: pred and target must be in [0, 1]");
    expect_error(loss_bce_grad(o, bt, REDUCTION_MEAN), "loss_bce_grad");
    expect_error(loss_bce_with_logits(o, bt, REDUCTION_MEAN), "loss_bce_with_logits: pred must be finite");
    expect_error(loss_hinge(o, bt, REDUCTION_MEAN), "loss_hinge: target must be in [-1, 1]");
    expect_error(loss_squared_hinge(o, bt, REDUCTION_MEAN), "loss_squared_hinge: target must be in [-1, 1]");
    expect_error(loss_focal(o, bt, 0.25, 2.0, REDUCTION_MEAN), "loss_focal: target must be 0 or 1");
    expect_error(loss_focal(o, o, 1.5, 2.0, REDUCTION_MEAN), "loss_focal: alpha");
    expect_error(loss_kl_div(o, bt, REDUCTION_MEAN), "loss_kl_div: target must be in [0, 1]");
    tensor_release(b);
    tensor_release(o);
    tensor_release(bt);
}

Test(loss_classification, shapes_reductions_and_null_are_checked)
{
    const double a[2] = {0.5, 0.5};
    const double b[3] = {0.5, 0.5, 0.5};
    tensor_t *x = vec64(a, 2);
    tensor_t *y = vec64(b, 3);

    expect_error(loss_bce(x, y, REDUCTION_MEAN), "loss_bce: pred and target must have the same shape");
    expect_error(loss_bce(x, x, (reduction_t)7), "loss_bce: reduction 7 is invalid");
    expect_error(loss_hinge(NULL, x, REDUCTION_MEAN), "loss_hinge");
    expect_error(loss_cce(x, NULL, REDUCTION_MEAN), "loss_cce");
    tensor_release(x);
    tensor_release(y);
}

Test(loss_classification, float32_inputs_give_float32_results)
{
    const float p[2] = {0.25f, 0.75f};
    const float t[2] = {0.0f, 1.0f};
    uint64_t n = 2;
    tensor_t *pred = tensor_from_data(p, sizeof(p), 1, &n, DT_FLOAT32);
    tensor_t *target = tensor_from_data(t, sizeof(t), 1, &n, DT_FLOAT32);
    tensor_t *loss = loss_bce(pred, target, REDUCTION_MEAN);
    tensor_t *grad = loss_bce_grad(pred, target, REDUCTION_MEAN);
    float v = 0.0f;

    cr_assert_not_null(loss, "%s", last_error());
    cr_assert_eq(tensor_dtype(loss), DT_FLOAT32);
    cr_assert_eq(tensor_dtype(grad), DT_FLOAT32);
    cr_assert(tensor_get(loss, NULL, 0, &v));
    cr_assert_float_eq(v, -log(0.75), 1e-6);
    tensor_release(pred);
    tensor_release(target);
    tensor_release(loss);
    tensor_release(grad);
}

Test(loss_classification, integer_inputs_give_float64_results)
{
    const int64_t p[2] = {1, 0};
    const int64_t t[2] = {1, 0};
    uint64_t n = 2;
    tensor_t *pred = tensor_from_data(p, sizeof(p), 1, &n, DT_INT64);
    tensor_t *target = tensor_from_data(t, sizeof(t), 1, &n, DT_INT64);
    tensor_t *loss = loss_hinge(pred, target, REDUCTION_SUM);

    cr_assert_not_null(loss, "%s", last_error());
    cr_assert_eq(tensor_dtype(loss), DT_FLOAT64);
    tensor_release(pred);
    tensor_release(target);
    tensor_release(loss);
}
