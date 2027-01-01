/*
** EPITECH PROJECT, 2026
** tensor_backend
** File description:
** loss_dice, wasserstein, contrastive, cosine_embedding and triplet unit tests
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

static const double P4[4] = {0.90000000000000002, 0.10000000000000001, 0.80000000000000004, 0.29999999999999999};
static const double T4[4] = {1, 0, 1, 0};
static const double U[3] = {1, 2, 2};
static const double V[3] = {1.5, 0, 3};

PAIR(dice, x->a)
PAIR0(wasserstein)
PAIR(contrastive, x->a, x->b)
PAIR(cosine_embedding, (int)x->a, x->b)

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

Test(loss_vectors, dice_matches_the_reference)
{
    tensor_t *pred = vec64(P4, 4);
    tensor_t *target = vec64(T4, 4);
    tensor_t *loss = loss_dice(pred, target, 1.0);

    cr_assert_float_eq(scalar_of(loss), 0.13725490196078416, 1e-12);
    tensor_release(pred);
    tensor_release(target);
    tensor_release(loss);
}

Test(loss_vectors, dice_of_a_perfect_prediction_is_zero)
{
    tensor_t *target = vec64(T4, 4);
    tensor_t *loss = loss_dice(target, target, 1e-6);

    cr_assert_float_eq(scalar_of(loss), 0.0, 1e-9);
    tensor_release(target);
    tensor_release(loss);
}

Test(loss_vectors, wasserstein_matches_the_reference_and_has_a_constant_gradient)
{
    tensor_t *pred = vec64(P4, 4);
    tensor_t *target = vec64(T4, 4);
    tensor_t *loss = loss_wasserstein(pred, target);
    tensor_t *grad = loss_wasserstein_grad(pred, target);

    cr_assert_float_eq(scalar_of(loss), -0.025000000000000015, 1e-12);
    for (size_t i = 0; i < 4; i++)
        cr_assert_float_eq(DATA(grad)[i], -0.25, 1e-12);
    tensor_release(pred);
    tensor_release(target);
    tensor_release(loss);
    tensor_release(grad);
}

Test(loss_vectors, contrastive_matches_the_reference_for_similar_and_different_pairs)
{
    tensor_t *pred = vec64(U, 3);
    tensor_t *target = vec64(V, 3);
    tensor_t *same = loss_contrastive(pred, target, 1.0, 2.0);
    tensor_t *diff = loss_contrastive(pred, target, 0.0, 2.0);
    tensor_t *far = loss_contrastive(pred, target, 0.0, 0.5);

    cr_assert_float_eq(scalar_of(same), 5.25, 1e-12);
    cr_assert_float_eq(scalar_of(diff), 0, 1e-12);
    cr_assert_float_eq(scalar_of(far), 0.0, 1e-12);
    tensor_release(pred);
    tensor_release(target);
    tensor_release(same);
    tensor_release(diff);
    tensor_release(far);
}

Test(loss_vectors, cosine_embedding_matches_the_reference)
{
    tensor_t *pred = vec64(U, 3);
    tensor_t *target = vec64(V, 3);
    tensor_t *similar = loss_cosine_embedding(pred, target, 1, 0.0);
    tensor_t *different = loss_cosine_embedding(pred, target, -1, 0.0);
    tensor_t *margin = loss_cosine_embedding(pred, target, -1, 0.99);

    cr_assert_float_eq(scalar_of(similar), 0.2546440075000701, 1e-12);
    cr_assert_float_eq(scalar_of(different), 0.7453559924999299, 1e-12);
    cr_assert_float_eq(scalar_of(margin), 0.0, 1e-12);
    tensor_release(pred);
    tensor_release(target);
    tensor_release(similar);
    tensor_release(different);
    tensor_release(margin);
}

static const case_t CASES[] = {
    {"dice", v_dice, g_dice, 1.0, 0, 1, {4, 0}, P4, T4, NULL, 0},
    {"dice small epsilon", v_dice, g_dice, 1e-3, 0, 1, {4, 0}, P4, T4, NULL, 0},
    {"wasserstein", v_wasserstein, g_wasserstein, 0, 0, 1, {4, 0}, P4, T4, NULL, 0},
    {"contrastive similar", v_contrastive, g_contrastive, 1.0, 2.0, 1, {3, 0}, U, V, NULL, 0},
    {"contrastive different", v_contrastive, g_contrastive, 0.0, 4.0, 1, {3, 0}, U, V, NULL, 0},
    {"contrastive mixed", v_contrastive, g_contrastive, 0.5, 4.0, 1, {3, 0}, U, V, NULL, 0},
    {"cosine similar", v_cosine_embedding, g_cosine_embedding, 1, 0.0, 1, {3, 0}, U, V, NULL, 0},
    {"cosine different", v_cosine_embedding, g_cosine_embedding, -1, 0.0, 1, {3, 0}, U, V, NULL, 0},
};

Test(loss_vectors, gradients_match_the_finite_differences)
{
    for (size_t i = 0; i < sizeof(CASES) / sizeof(CASES[0]); i++)
        run_case(&CASES[i], true);
}

Test(loss_vectors, contrastive_gradient_of_identical_vectors_is_zero_for_different_pairs)
{
    tensor_t *pred = vec64(U, 3);
    tensor_t *grad = loss_contrastive_grad(pred, pred, 0.0, 2.0);

    cr_assert_not_null(grad, "%s", last_error());
    for (size_t i = 0; i < 3; i++)
        cr_assert_eq(DATA(grad)[i], 0.0);
    tensor_release(pred);
    tensor_release(grad);
}

static tensor_t *triplet_tensor(const double *data)
{
    uint64_t n = 2;

    return tensor64(1, &n, data);
}

Test(loss_vectors, triplet_matches_the_reference)
{
    const double anchor[2] = {0.0, 0.0};
    const double positive[2] = {1.0, 0.0};
    const double negative[2] = {0.0, 1.5};
    tensor_t *a = triplet_tensor(anchor);
    tensor_t *p = triplet_tensor(positive);
    tensor_t *n = triplet_tensor(negative);
    tensor_t *active = loss_triplet(a, p, n, 1.0);
    tensor_t *inactive = loss_triplet(a, p, n, 0.25);

    cr_assert_float_eq(scalar_of(active), 0.5, 1e-12);
    cr_assert_float_eq(scalar_of(inactive), 0.0, 1e-12);
    tensor_release(a);
    tensor_release(p);
    tensor_release(n);
    tensor_release(active);
    tensor_release(inactive);
}

Test(loss_vectors, triplet_gradient_has_one_row_per_input_and_matches_the_finite_differences)
{
    const double base[3][2] = {{0.2, -0.1}, {1.0, 0.4}, {0.3, 0.9}};
    const double h = 1e-7;
    double work[3][2];
    tensor_t *in[3];
    tensor_t *grad;
    tensor_t *up;
    tensor_t *dn;
    double numeric;

    for (int i = 0; i < 3; i++)
        in[i] = triplet_tensor(base[i]);
    grad = loss_triplet_grad(in[0], in[1], in[2], 1.0);
    cr_assert_not_null(grad, "%s", last_error());
    cr_assert_eq(tensor_ndim(grad), 2);
    cr_assert_eq(tensor_shape(grad)[0], 3);
    cr_assert_eq(tensor_shape(grad)[1], 2);
    for (int r = 0; r < 3; r++)
        for (int c = 0; c < 2; c++){
            memcpy(work, base, sizeof(work));
            work[r][c] += h;
            tensor_t *x0 = triplet_tensor(work[0]);
            tensor_t *x1 = triplet_tensor(work[1]);
            tensor_t *x2 = triplet_tensor(work[2]);
            up = loss_triplet(x0, x1, x2, 1.0);
            work[r][c] -= 2.0 * h;
            tensor_release(x0);
            tensor_release(x1);
            tensor_release(x2);
            x0 = triplet_tensor(work[0]);
            x1 = triplet_tensor(work[1]);
            x2 = triplet_tensor(work[2]);
            dn = loss_triplet(x0, x1, x2, 1.0);
            numeric = (scalar_of(up) - scalar_of(dn)) / (2.0 * h);
            cr_assert(fabs(numeric - DATA(grad)[r * 2 + c]) < 1e-5, "row %d col %d: %g vs %g",
                      r, c, numeric, DATA(grad)[r * 2 + c]);
            tensor_release(x0);
            tensor_release(x1);
            tensor_release(x2);
            tensor_release(up);
            tensor_release(dn);
        }
    for (int i = 0; i < 3; i++)
        tensor_release(in[i]);
    tensor_release(grad);
}

Test(loss_vectors, triplet_gradient_is_zero_when_the_margin_is_respected)
{
    const double anchor[2] = {0.0, 0.0};
    const double positive[2] = {1.0, 0.0};
    const double negative[2] = {0.0, 1.5};
    tensor_t *a = triplet_tensor(anchor);
    tensor_t *p = triplet_tensor(positive);
    tensor_t *n = triplet_tensor(negative);
    tensor_t *grad = loss_triplet_grad(a, p, n, 0.25);

    for (size_t i = 0; i < 6; i++)
        cr_assert_eq(DATA(grad)[i], 0.0);
    tensor_release(a);
    tensor_release(p);
    tensor_release(n);
    tensor_release(grad);
}

Test(loss_vectors, invalid_inputs_are_refused_with_a_clear_message)
{
    const double out[2] = {1.5, 0.5};
    const double inf[2] = {INFINITY, 0.5};
    const double zero[2] = {0.0, 0.0};
    const double ok[2] = {0.5, 0.5};
    tensor_t *o = triplet_tensor(out);
    tensor_t *i = triplet_tensor(inf);
    tensor_t *z = triplet_tensor(zero);
    tensor_t *k = triplet_tensor(ok);
    tensor_t *three = vec64(U, 3);

    expect_error(loss_dice(o, k, 1.0), "loss_dice: pred must be finite numbers in [0, 1]");
    expect_error(loss_dice(k, k, 0.0), "loss_dice: epsilon must be positive");
    expect_error(loss_dice(k, three, 1.0), "loss_dice: pred and target must have the same shape");
    expect_error(loss_wasserstein(i, k), "loss_wasserstein: critic scores must be finite");
    expect_error(loss_contrastive(k, k, 2.0, 1.0), "loss_contrastive: label must be in [0, 1]");
    expect_error(loss_cosine_embedding(k, k, 0, 0.0), "loss_cosine_embedding: label must be -1 or 1");
    expect_error(loss_cosine_embedding(k, k, 1, 2.0), "margin in [-1, 1]");
    expect_error(loss_cosine_embedding(z, k, 1, 0.0), "the cosine similarity is undefined for a zero vector");
    expect_error(loss_triplet(k, k, k, 0.0), "loss_triplet: margin must be positive");
    expect_error(loss_triplet(k, k, three, 1.0), "loss_triplet");
    expect_error(loss_triplet(NULL, k, k, 1.0), "loss_triplet");
    tensor_release(o); tensor_release(i); tensor_release(z); tensor_release(k); tensor_release(three);
}
