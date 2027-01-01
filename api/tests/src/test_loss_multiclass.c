/*
** EPITECH PROJECT, 2026
** tensor_backend
** File description:
** loss_cross_entropy, nll, sparse_cce and brier unit tests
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

static const double E_CROSS_ENTROPY[3] = {0.41703001627783376, 0.22004952302053749, 1.09861228866811};
static const double E_NLL[3] = {0.5, 0.29999999999999999, 1};
static const double E_SPARSE_CCE[3] = {0.35667494393873245, 0.51082562376599072, 0.916290731874155};
static const double E_BRIER[3] = {0.14000000000000004, 0.24500000000000002, 0.54000000000000004};
static const double SCORES[9] = {2, 1, 0.10000000000000001, 0.5, 2.5, 0.29999999999999999, 1, 1, 1};
static const double LOGPROBS[9] = {-0.5, -1.5, -2.5, -2, -0.29999999999999999, -3, -1.2, -1.1000000000000001, -1};
static const double PROBS[9] = {0.69999999999999996, 0.20000000000000001, 0.10000000000000001, 0.25, 0.59999999999999998, 0.14999999999999999, 0.29999999999999999, 0.29999999999999999, 0.40000000000000002};
static const int64_t LABELS[3] = {0, 1, 2};

PAIR(cross_entropy, x->red)
PAIR(nll, x->red)
PAIR(sparse_cce, x->red)
PAIR(brier, x->red)

typedef struct {
    const char *name;
    fn_t value;
    fn_t grad;
    const double *pred;
    const double *expected;
} case_t;

#define C(f, p, e) {#f, v_##f, g_##f, p, e}

static const case_t CASES[] = {
    C(cross_entropy, SCORES, E_CROSS_ENTROPY), C(nll, LOGPROBS, E_NLL),
    C(sparse_cce, PROBS, E_SPARSE_CCE), C(brier, PROBS, E_BRIER),
};

static tensor_t *labels_tensor(const int64_t *l, uint64_t n)
{
    tensor_t *t = tensor_from_data(l, n * sizeof(int64_t), 1, &n, DT_INT64);

    cr_assert_not_null(t, "%s", last_error());
    return t;
}

static void expect_error(tensor_t *result, const char *fragment)
{
    cr_assert_null(result, "an error was expected");
    cr_assert_not_null(strstr(last_error(), fragment), "'%s' not in '%s'", fragment, last_error());
}

Test(loss_multiclass, values_match_the_reference_for_every_reduction)
{
    tensor_t *labels = labels_tensor(LABELS, 3);

    for (size_t i = 0; i < sizeof(CASES) / sizeof(CASES[0]); i++){
        tensor_t *pred = tensor64(2, (uint64_t[2]){3, 3}, CASES[i].pred);
        ctx_t ctx = {labels, NULL, 0, 0, REDUCTION_NONE};

        check_values(CASES[i].name, CASES[i].value, ctx, pred, CASES[i].expected, 3);
        tensor_release(pred);
    }
    tensor_release(labels);
}

Test(loss_multiclass, gradients_match_the_finite_differences)
{
    tensor_t *labels = labels_tensor(LABELS, 3);

    for (size_t i = 0; i < sizeof(CASES) / sizeof(CASES[0]); i++){
        tensor_t *pred = tensor64(2, (uint64_t[2]){3, 3}, CASES[i].pred);
        ctx_t ctx = {labels, NULL, 0, 0, REDUCTION_NONE};

        check_gradient(CASES[i].name, CASES[i].value, CASES[i].grad, ctx, pred);
        tensor_release(pred);
    }
    tensor_release(labels);
}

Test(loss_multiclass, cross_entropy_gradient_is_softmax_minus_one_hot_over_the_rows)
{
    tensor_t *pred = tensor64(2, (uint64_t[2]){3, 3}, SCORES);
    tensor_t *labels = labels_tensor(LABELS, 3);
    tensor_t *grad = loss_cross_entropy_grad(pred, labels, REDUCTION_MEAN);
    double sum;
    double soft;

    for (size_t r = 0; r < 3; r++){
        sum = 0.0;
        for (size_t c = 0; c < 3; c++)
            sum += exp(SCORES[r * 3 + c]);
        for (size_t c = 0; c < 3; c++){
            soft = exp(SCORES[r * 3 + c]) / sum - (c == (size_t)LABELS[r] ? 1.0 : 0.0);
            cr_assert_float_eq(DATA(grad)[r * 3 + c], soft / 3.0, 1e-12);
        }
    }
    tensor_release(pred);
    tensor_release(labels);
    tensor_release(grad);
}

Test(loss_multiclass, cross_entropy_is_stable_for_huge_scores)
{
    const double s[3] = {1000.0, 0.0, -1000.0};
    const int64_t l[1] = {1};
    uint64_t n = 3;
    tensor_t *pred = tensor64(1, &n, s);
    tensor_t *labels = tensor_from_data(l, sizeof(l), 0, NULL, DT_INT64);
    tensor_t *loss = loss_cross_entropy(pred, labels, REDUCTION_SUM);

    cr_assert_not_null(loss, "%s", last_error());
    cr_assert_float_eq(scalar_of(loss), 1000.0, 1e-9);
    tensor_release(pred);
    tensor_release(labels);
    tensor_release(loss);
}

Test(loss_multiclass, labels_may_use_any_integer_dtype)
{
    const int32_t l[3] = {0, 1, 2};
    uint64_t n = 3;
    tensor_t *pred = tensor64(2, (uint64_t[2]){3, 3}, SCORES);
    tensor_t *labels = tensor_from_data(l, sizeof(l), 1, &n, DT_INT32);
    tensor_t *loss = loss_cross_entropy(pred, labels, REDUCTION_SUM);

    cr_assert_not_null(loss, "%s", last_error());
    cr_assert_float_eq(scalar_of(loss), E_CROSS_ENTROPY[0] + E_CROSS_ENTROPY[1] + E_CROSS_ENTROPY[2], 1e-9);
    tensor_release(pred);
    tensor_release(labels);
    tensor_release(loss);
}

Test(loss_multiclass, invalid_inputs_are_refused_with_a_clear_message)
{
    const int64_t out[3] = {0, 3, 2};
    const int64_t neg[3] = {0, -1, 2};
    const int64_t two[2] = {0, 1};
    const double wrong_sum[3] = {0.5, 0.5, 0.5};
    const double zero_p[3] = {0.0, 0.5, 0.5};
    tensor_t *pred = tensor64(2, (uint64_t[2]){3, 3}, SCORES);
    tensor_t *lp = tensor64(2, (uint64_t[2]){3, 3}, LOGPROBS);
    tensor_t *pr = tensor64(2, (uint64_t[2]){3, 3}, PROBS);
    tensor_t *bad_hi = labels_tensor(out, 3);
    tensor_t *bad_lo = labels_tensor(neg, 3);
    tensor_t *short_l = labels_tensor(two, 2);
    tensor_t *floats = vec64(SCORES, 3);
    tensor_t *row = vec64(wrong_sum, 3);
    tensor_t *row0 = vec64(zero_p, 3);
    tensor_t *one = tensor_from_data((int64_t[1]){0}, sizeof(int64_t), 0, NULL, DT_INT64);

    expect_error(loss_cross_entropy(pred, bad_hi, REDUCTION_MEAN), "loss_cross_entropy: class 3 out of range [0, 3) at row 1");
    expect_error(loss_cross_entropy(pred, bad_lo, REDUCTION_MEAN), "out of range");
    expect_error(loss_cross_entropy(pred, short_l, REDUCTION_MEAN), "labels must have the shape of pred without its last dimension");
    expect_error(loss_cross_entropy(pred, floats, REDUCTION_MEAN), "labels must be an integer tensor");
    expect_error(loss_nll(pr, (tensor_t *)one, REDUCTION_MEAN), "loss_nll");
    expect_error(loss_sparse_cce(row, one, REDUCTION_MEAN), "the probabilities of a row must sum to 1");
    expect_error(loss_brier(row, one, REDUCTION_MEAN), "the probabilities of a row must sum to 1");
    expect_error(loss_cross_entropy(NULL, one, REDUCTION_MEAN), "loss_cross_entropy");
    expect_error(loss_cross_entropy(pred, NULL, REDUCTION_MEAN), "loss_cross_entropy");
    expect_error(loss_cross_entropy(pred, bad_hi, (reduction_t)9), "reduction");
    tensor_release(pred); tensor_release(lp); tensor_release(pr);
    tensor_release(bad_hi); tensor_release(bad_lo); tensor_release(short_l);
    tensor_release(floats); tensor_release(row); tensor_release(row0); tensor_release(one);
}

Test(loss_multiclass, nll_refuses_a_positive_log_probability)
{
    const double row[3] = {0.5, -1.0, -2.0};
    const int64_t l[1] = {0};
    uint64_t n = 3;
    tensor_t *pred = tensor64(1, &n, row);
    tensor_t *labels = tensor_from_data(l, sizeof(l), 0, NULL, DT_INT64);

    expect_error(loss_nll(pred, labels, REDUCTION_MEAN), "loss_nll: log-probability 0.5 must not be positive");
    tensor_release(pred);
    tensor_release(labels);
}

Test(loss_multiclass, sparse_cce_refuses_a_zero_probability_on_the_true_class)
{
    const double row[3] = {0.0, 0.5, 0.5};
    const int64_t l[1] = {0};
    uint64_t n = 3;
    tensor_t *pred = tensor64(1, &n, row);
    tensor_t *labels = tensor_from_data(l, sizeof(l), 0, NULL, DT_INT64);

    expect_error(loss_sparse_cce(pred, labels, REDUCTION_MEAN), "the probability of class 0 must be positive");
    tensor_release(pred);
    tensor_release(labels);
}

Test(loss_multiclass, a_single_row_can_be_a_rank_one_tensor_with_a_rank_zero_label)
{
    const int64_t l[1] = {2};
    uint64_t n = 3;
    tensor_t *pred = tensor64(1, &n, SCORES);
    tensor_t *labels = tensor_from_data(l, sizeof(l), 0, NULL, DT_INT64);
    tensor_t *loss = loss_cross_entropy(pred, labels, REDUCTION_MEAN);

    cr_assert_not_null(loss, "%s", last_error());
    cr_assert_float_eq(scalar_of(loss), log(exp(SCORES[0]) + exp(SCORES[1]) + exp(SCORES[2])) - SCORES[2], 1e-9);
    tensor_release(pred);
    tensor_release(labels);
    tensor_release(loss);
}
