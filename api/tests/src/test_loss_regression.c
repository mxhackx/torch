/*
** EPITECH PROJECT, 2026
** tensor_backend
** File description:
** loss_mse, mae, huber, smooth_l1, log_cosh, poisson, mape, mspe, msle, pinball, weighted_mse and rmse unit tests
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

static const double PRED[4] = {2.5, 0.4, 2.1, 7.8};
static const double TARGET[4] = {3.0, 0.5, 2.0, 8.0};
static const double WEIGHT[4] = {1.0, 2.0, 0.5, 3.0};
static const double E_MSE[4] = {0.25, 0.009999999999999995, 0.010000000000000018, 0.04000000000000007};
static const double E_MAE[4] = {0.5, 0.099999999999999978, 0.10000000000000009, 0.20000000000000018};
static const double E_HUBER[4] = {0.105, 0.0049999999999999975, 0.0050000000000000088, 0.020000000000000035};
static const double E_SMOOTH_L1[4] = {0.34999999999999998, 0.016666666666666659, 0.016666666666666698, 0.066666666666666791};
static const double E_LOG_COSH[4] = {0.12011450695827745, 0.004991688821646436, 0.004991688821646436, 0.01986807184000736};
static const double E_POISSON[4] = {-0.24887219562246532, 0.85814536593707746, 0.61612531054124542, -8.6329898695643692};
static const double E_MAPE[4] = {16.666666666666664, 19.999999999999996, 5.0000000000000044, 2.5000000000000022};
static const double E_MSPE[4] = {0.027777777777777776, 0.03999999999999998, 0.0025000000000000044, 0.0006250000000000011};
static const double E_MSLE[4] = {0.017830632816244387, 0.0047600163160150038, 0.0010751724807631291, 0.00050502925014740468};
static const double E_PINBALL[4] = {0.34999999999999998, 0.069999999999999979, 0.03000000000000003, 0.14000000000000012};
static const double E_WEIGHTED_MSE[4] = {0.25, 0.01999999999999999, 0.0050000000000000088, 0.12000000000000022};

PAIR(mse, x->red)
PAIR(mae, x->red)
PAIR(huber, x->a, x->red)
PAIR(smooth_l1, x->a, x->red)
PAIR(log_cosh, x->red)
PAIR(poisson, x->red)
PAIR(mape, x->red)
PAIR(mspe, x->red)
PAIR(msle, x->red)
PAIR(pinball, x->a, x->red)
PAIR(weighted_mse, x->weight, x->red)

typedef struct {
    const char *name;
    fn_t value;
    fn_t grad;
    double a;
    const double *expected;
} case_t;

#define CASE(f, par, e) {#f, v_##f, g_##f, par, e}

static const case_t CASES[] = {
    CASE(mse, 0, E_MSE), CASE(mae, 0, E_MAE), CASE(huber, 0.3, E_HUBER),
    CASE(smooth_l1, 0.3, E_SMOOTH_L1), CASE(log_cosh, 0, E_LOG_COSH),
    CASE(poisson, 0, E_POISSON), CASE(mape, 0, E_MAPE), CASE(mspe, 0, E_MSPE),
    CASE(msle, 0, E_MSLE), CASE(pinball, 0.7, E_PINBALL), CASE(weighted_mse, 0, E_WEIGHTED_MSE),
};

Test(loss_regression, values_match_the_reference_for_every_reduction)
{
    tensor_t *pred = vec64(PRED, 4);
    tensor_t *target = vec64(TARGET, 4);
    tensor_t *weight = vec64(WEIGHT, 4);

    for (size_t i = 0; i < sizeof(CASES) / sizeof(CASES[0]); i++){
        ctx_t ctx = {target, weight, CASES[i].a, 0, REDUCTION_NONE};

        check_values(CASES[i].name, CASES[i].value, ctx, pred, CASES[i].expected, 4);
    }
    tensor_release(pred);
    tensor_release(target);
    tensor_release(weight);
}

Test(loss_regression, gradients_match_the_finite_differences)
{
    tensor_t *pred = vec64(PRED, 4);
    tensor_t *target = vec64(TARGET, 4);
    tensor_t *weight = vec64(WEIGHT, 4);

    for (size_t i = 0; i < sizeof(CASES) / sizeof(CASES[0]); i++){
        ctx_t ctx = {target, weight, CASES[i].a, 0, REDUCTION_NONE};

        check_gradient(CASES[i].name, CASES[i].value, CASES[i].grad, ctx, pred);
    }
    tensor_release(pred);
    tensor_release(target);
    tensor_release(weight);
}

Test(loss_regression, mse_of_known_numbers)
{
    const double p[3] = {1.0, 2.0, 3.0};
    const double t[3] = {1.0, 2.0, 5.0};
    tensor_t *pred = vec64(p, 3);
    tensor_t *target = vec64(t, 3);
    tensor_t *mean = loss_mse(pred, target, REDUCTION_MEAN);
    tensor_t *grad = loss_mse_grad(pred, target, REDUCTION_MEAN);

    cr_assert_float_eq(scalar_of(mean), 4.0 / 3.0, 1e-12);
    cr_assert_float_eq(DATA(grad)[2], -4.0 / 3.0, 1e-12);
    cr_assert_float_eq(DATA(grad)[0], 0.0, 1e-12);
    tensor_release(pred);
    tensor_release(target);
    tensor_release(mean);
    tensor_release(grad);
}

Test(loss_regression, huber_is_quadratic_near_zero_and_linear_far_away)
{
    const double p[2] = {0.1, 5.0};
    const double t[2] = {0.0, 0.0};
    tensor_t *pred = vec64(p, 2);
    tensor_t *target = vec64(t, 2);
    tensor_t *loss = loss_huber(pred, target, 1.0, REDUCTION_NONE);
    const double *d = DATA(loss);

    cr_assert_float_eq(d[0], 0.005, 1e-12);
    cr_assert_float_eq(d[1], 4.5, 1e-12);
    tensor_release(pred);
    tensor_release(target);
    tensor_release(loss);
}

Test(loss_regression, rmse_matches_the_reference_and_its_gradient)
{
    tensor_t *pred = vec64(PRED, 4);
    tensor_t *target = vec64(TARGET, 4);
    tensor_t *loss = loss_rmse(pred, target);
    tensor_t *grad = loss_rmse_grad(pred, target);
    const double *g = DATA(grad);
    double n = sqrt(0.077500000000000027);

    cr_assert_float_eq(scalar_of(loss), n, 1e-12);
    for (size_t i = 0; i < 4; i++)
        cr_assert_float_eq(g[i], (PRED[i] - TARGET[i]) / (4.0 * n), 1e-12);
    tensor_release(pred);
    tensor_release(target);
    tensor_release(loss);
    tensor_release(grad);
}

Test(loss_regression, rmse_of_equal_tensors_is_zero_with_a_zero_gradient)
{
    tensor_t *pred = vec64(PRED, 4);
    tensor_t *loss = loss_rmse(pred, pred);
    tensor_t *grad = loss_rmse_grad(pred, pred);

    cr_assert_eq(scalar_of(loss), 0.0);
    for (size_t i = 0; i < 4; i++)
        cr_assert_eq(DATA(grad)[i], 0.0);
    tensor_release(pred);
    tensor_release(loss);
    tensor_release(grad);
}

Test(loss_regression, weighted_mse_with_unit_weights_is_mse)
{
    const double ones[4] = {1.0, 1.0, 1.0, 1.0};
    tensor_t *pred = vec64(PRED, 4);
    tensor_t *target = vec64(TARGET, 4);
    tensor_t *w = vec64(ones, 4);
    tensor_t *a = loss_weighted_mse(pred, target, w, REDUCTION_MEAN);
    tensor_t *b = loss_mse(pred, target, REDUCTION_MEAN);

    cr_assert_float_eq(scalar_of(a), scalar_of(b), 1e-12);
    tensor_release(pred);
    tensor_release(target);
    tensor_release(w);
    tensor_release(a);
    tensor_release(b);
}

static void expect_error(tensor_t *result, const char *fragment)
{
    cr_assert_null(result, "an error was expected");
    cr_assert_not_null(strstr(last_error(), fragment), "'%s' not in '%s'", fragment, last_error());
}

Test(loss_regression, invalid_parameters_are_refused_with_a_clear_message)
{
    tensor_t *pred = vec64(PRED, 4);
    tensor_t *target = vec64(TARGET, 4);

    expect_error(loss_huber(pred, target, 0.0, REDUCTION_MEAN), "loss_huber: delta must be positive");
    expect_error(loss_huber_grad(pred, target, -1.0, REDUCTION_MEAN), "loss_huber_grad: delta");
    expect_error(loss_smooth_l1(pred, target, -0.5, REDUCTION_MEAN), "loss_smooth_l1: beta");
    expect_error(loss_pinball(pred, target, 1.5, REDUCTION_MEAN), "loss_pinball: q must be in [0, 1]");
    expect_error(loss_pinball(pred, target, NAN, REDUCTION_MEAN), "loss_pinball: q");
    tensor_release(pred);
    tensor_release(target);
}

Test(loss_regression, values_outside_the_domain_are_refused)
{
    const double neg[2] = {-1.5, 1.0};
    const double zero[2] = {0.0, 1.0};
    const double ok[2] = {1.0, 2.0};
    tensor_t *n = vec64(neg, 2);
    tensor_t *z = vec64(zero, 2);
    tensor_t *o = vec64(ok, 2);

    expect_error(loss_poisson(z, o, REDUCTION_MEAN), "loss_poisson: pred must be positive");
    expect_error(loss_mape(o, z, REDUCTION_MEAN), "loss_mape: target must not contain 0");
    expect_error(loss_mspe(o, z, REDUCTION_MEAN), "loss_mspe: target must not contain 0");
    expect_error(loss_msle(n, o, REDUCTION_MEAN), "loss_msle: pred and target must be greater than -1");
    expect_error(loss_msle_grad(o, n, REDUCTION_MEAN), "loss_msle_grad");
    tensor_release(n);
    tensor_release(z);
    tensor_release(o);
}

Test(loss_regression, weights_must_match_and_not_be_negative)
{
    const double neg[4] = {1.0, -1.0, 1.0, 1.0};
    const double two[2] = {1.0, 1.0};
    tensor_t *pred = vec64(PRED, 4);
    tensor_t *target = vec64(TARGET, 4);
    tensor_t *bad = vec64(neg, 4);
    tensor_t *short_w = vec64(two, 2);

    expect_error(loss_weighted_mse(pred, target, bad, REDUCTION_MEAN), "weight -1 must not be negative");
    expect_error(loss_weighted_mse(pred, target, short_w, REDUCTION_MEAN), "same shape");
    expect_error(loss_weighted_mse(pred, target, NULL, REDUCTION_MEAN), "loss_weighted_mse");
    tensor_release(pred);
    tensor_release(target);
    tensor_release(bad);
    tensor_release(short_w);
}
