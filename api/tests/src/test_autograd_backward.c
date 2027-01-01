/*
** EPITECH PROJECT, 2026
** tensor_backend
** File description:
** autograd backpropagation unit tests
*/
#include "main.h"
#include "../../src/autograd/include/proto.h"
#include "../../src/activation/include/proto.h"
#include "../../src/loss/include/proto.h"
#include <criterion/criterion.h>
#include <math.h>
#include <string.h>

#define DATA(t) ((double *)tensor_data((tensor_t *)(t)))

typedef autograd_node_t *(*bin_t)(autograd_node_t *, autograd_node_t *);
typedef autograd_node_t *(*un_t)(autograd_node_t *);

typedef struct {
    const char *name;
    uint8_t ndim_a;
    uint64_t shape_a[2];
    uint8_t ndim_b;
    uint64_t shape_b[2];
    double shift; /* soustrait aux valeurs de a, pour avoir des signes mêlés */
    bin_t bin;
    un_t un;
} case_t;

static size_t count_of(uint8_t ndim, const uint64_t *shape)
{
    size_t n = 1;

    for (uint8_t i = 0; i < ndim; i++)
        n *= shape[i];
    return n;
}

static tensor_t *filled(uint8_t ndim, const uint64_t *shape, double start, double step, double shift)
{
    size_t n = count_of(ndim, shape);
    double values[64];

    cr_assert_leq(n, 64);
    for (size_t i = 0; i < n; i++)
        values[i] = start + step * (double)i - shift;
    tensor_t *t = tensor_from_data(values, n * sizeof(double), ndim, shape, DT_FLOAT64);
    cr_assert_not_null(t, "%s", last_error());
    return t;
}

/* Réduit un résultat à un scalaire pondéré : somme de out * w, w distincts. */
static autograd_node_t *scalarize(autograd_node_t *out)
{
    autograd_node_t *w;
    autograd_node_t *prod;
    autograd_node_t *cur;

    cr_assert_not_null(out, "%s", last_error());
    w = autograd_leaf(filled(tensor_ndim(out->value), tensor_shape(out->value), 0.7, 0.53, 0.0), false);
    prod = autograd_mul(out, w);
    autograd_release(w);
    autograd_release(out);
    cr_assert_not_null(prod, "%s", last_error());
    while (tensor_ndim(prod->value) > 0){
        cur = autograd_sum(prod, 0, false);
        autograd_release(prod);
        prod = cur;
        cr_assert_not_null(prod, "%s", last_error());
    }
    return prod;
}

static double run(const case_t *c, const tensor_t *a, const tensor_t *b, autograd_node_t **ga,
                  autograd_node_t **gb, bool grad)
{
    autograd_node_t *na = autograd_leaf(tensor_clone(a), grad);
    autograd_node_t *nb = b ? autograd_leaf(tensor_clone(b), grad) : NULL;
    autograd_node_t *root = scalarize(c->un ? c->un(na) : c->bin(na, nb));
    double value = DATA(root->value)[0];

    if (grad){
        cr_assert(autograd_backward(root), "%s: %s", c->name, last_error());
        *ga = autograd_retain(na);
        *gb = nb ? autograd_retain(nb) : NULL;
    }
    autograd_release(root);
    autograd_release(na);
    autograd_release(nb);
    return value;
}

static void check_input(const case_t *c, const tensor_t *a, const tensor_t *b, bool perturb_b,
                        const tensor_t *analytic)
{
    const double h = 1e-6;
    const tensor_t *base = perturb_b ? b : a;
    size_t n = tensor_numel(base);

    for (size_t i = 0; i < n; i++){
        tensor_t *up = tensor_clone(base);
        tensor_t *dn = tensor_clone(base);
        double f1;
        double f2;

        DATA(up)[i] += h;
        DATA(dn)[i] -= h;
        f1 = perturb_b ? run(c, a, up, NULL, NULL, false) : run(c, up, b, NULL, NULL, false);
        f2 = perturb_b ? run(c, a, dn, NULL, NULL, false) : run(c, dn, b, NULL, NULL, false);
        cr_assert(fabs((f1 - f2) / (2.0 * h) - DATA(analytic)[i]) <= 1e-5 * (1.0 + fabs(DATA(analytic)[i])),
                  "%s %s[%zu]: numeric %.9g, analytic %.9g", c->name, perturb_b ? "b" : "a", i,
                  (f1 - f2) / (2.0 * h), DATA(analytic)[i]);
        tensor_release(up);
        tensor_release(dn);
    }
}

static void check_case(const case_t *c)
{
    tensor_t *a = filled(c->ndim_a, c->shape_a, 0.5, 0.31, c->shift);
    tensor_t *b = c->un ? NULL : filled(c->ndim_b, c->shape_b, 0.6, 0.43, 0.0);
    autograd_node_t *ga = NULL;
    autograd_node_t *gb = NULL;

    run(c, a, b, &ga, &gb, true);
    cr_assert_not_null(ga->grad, "%s: a has no gradient", c->name);
    check_input(c, a, b, false, ga->grad);
    if (gb){
        cr_assert_not_null(gb->grad, "%s: b has no gradient", c->name);
        check_input(c, a, b, true, gb->grad);
    }
    autograd_release(ga);
    autograd_release(gb);
    tensor_release(a);
    tensor_release(b);
}

/* ----- enveloppes pour les opérations à paramètres ----- */
static autograd_node_t *sum0(autograd_node_t *a) { return autograd_sum(a, 0, false); }
static autograd_node_t *sum1k(autograd_node_t *a) { return autograd_sum(a, 1, true); }
static autograd_node_t *mean1(autograd_node_t *a) { return autograd_mean(a, -1, false); }
static autograd_node_t *mean0k(autograd_node_t *a) { return autograd_mean(a, 0, true); }
static autograd_node_t *max1(autograd_node_t *a) { return autograd_max(a, 1, false); }
static autograd_node_t *min0k(autograd_node_t *a) { return autograd_min(a, 0, true); }
static autograd_node_t *tr(autograd_node_t *a) { return autograd_transpose(a, 0, 1); }
static autograd_node_t *unsq(autograd_node_t *a) { return autograd_unsqueeze(a, 1); }
static autograd_node_t *exp23(autograd_node_t *a)
{
    return autograd_expand(a, 2, (uint64_t[2]){4, 3});
}
static autograd_node_t *cast64(autograd_node_t *a) { return autograd_cast(a, DT_FLOAT64); }
static autograd_node_t *sq_after_unsq(autograd_node_t *a)
{
    autograd_node_t *u = autograd_unsqueeze(a, 0);
    autograd_node_t *s = autograd_squeeze(u);

    autograd_release(u);
    return s;
}

static autograd_node_t *act_leaky(autograd_node_t *a) { return autograd_leaky_relu(a, 0.1); }
static autograd_node_t *act_elu(autograd_node_t *a) { return autograd_elu(a, 0.7); }

/* Perte contre une cible fixe : une feuille qui ne demande pas de gradient. */
static autograd_node_t *with_target(autograd_node_t *a, autograd_node_t *(*loss)(autograd_node_t *, autograd_node_t *))
{
    autograd_node_t *t = autograd_leaf(filled(tensor_ndim(a->value), tensor_shape(a->value),
                                              0.15, 0.11, 0.0), false);
    autograd_node_t *r = loss(a, t);

    autograd_release(t);
    return r;
}
static autograd_node_t *l_mse(autograd_node_t *a, autograd_node_t *t) { return autograd_loss_mse(a, t, REDUCTION_MEAN); }
static autograd_node_t *l_huber(autograd_node_t *a, autograd_node_t *t) { return autograd_loss_huber(a, t, 0.3, REDUCTION_SUM); }
static autograd_node_t *l_logits(autograd_node_t *a, autograd_node_t *t) { return autograd_loss_bce_with_logits(a, t, REDUCTION_NONE); }
static autograd_node_t *l_kl(autograd_node_t *a, autograd_node_t *t) { return autograd_loss_cce(a, t, REDUCTION_NONE); }
static autograd_node_t *f_mse(autograd_node_t *a) { return with_target(a, l_mse); }
static autograd_node_t *f_huber(autograd_node_t *a) { return with_target(a, l_huber); }
static autograd_node_t *f_logits(autograd_node_t *a) { return with_target(a, l_logits); }
static autograd_node_t *f_cce(autograd_node_t *a) { return with_target(a, l_kl); }
static autograd_node_t *soft_cce(autograd_node_t *a)
{
    autograd_node_t *s = autograd_softmax(a);
    autograd_node_t *r = f_cce(s);

    autograd_release(s);
    return r;
}

static const case_t FUSED_CASES[] = {
    {"sigmoid", 2, {2, 3}, 0, {0, 0}, 0.9, NULL, autograd_sigmoid},
    {"tanh", 2, {2, 3}, 0, {0, 0}, 0.9, NULL, autograd_tanh},
    {"relu", 2, {2, 3}, 0, {0, 0}, 0.9, NULL, autograd_relu},
    {"gelu", 2, {2, 3}, 0, {0, 0}, 0.9, NULL, autograd_gelu},
    {"identity", 2, {2, 3}, 0, {0, 0}, 0, NULL, autograd_identity},
    {"leaky_relu", 2, {2, 3}, 0, {0, 0}, 0.9, NULL, act_leaky},
    {"elu", 2, {2, 3}, 0, {0, 0}, 0.9, NULL, act_elu},
    {"softmax", 2, {2, 3}, 0, {0, 0}, 0, NULL, autograd_softmax},
    {"log_softmax", 2, {2, 3}, 0, {0, 0}, 0, NULL, autograd_log_softmax},
    {"mse", 2, {2, 3}, 0, {0, 0}, 0, NULL, f_mse},
    {"huber", 2, {2, 3}, 0, {0, 0}, 0, NULL, f_huber},
    {"bce_with_logits", 2, {2, 3}, 0, {0, 0}, 0, NULL, f_logits},
    {"softmax then cce", 2, {2, 3}, 0, {0, 0}, 0, NULL, soft_cce},
};

Test(autograd_backward, fused_activations_and_losses_match_the_finite_differences)
{
    for (size_t i = 0; i < sizeof(FUSED_CASES) / sizeof(FUSED_CASES[0]); i++)
        check_case(&FUSED_CASES[i]);
}

static const case_t BINARY_CASES[] = {
    {"add", 2, {2, 3}, 2, {2, 3}, 0, autograd_add, NULL},
    {"add broadcast row", 2, {2, 3}, 1, {3, 0}, 0, autograd_add, NULL},
    {"add broadcast column", 2, {2, 3}, 2, {2, 1}, 0, autograd_add, NULL},
    {"add scalar", 2, {2, 3}, 0, {0, 0}, 0, autograd_add, NULL},
    {"sub", 2, {2, 3}, 2, {2, 3}, 0, autograd_sub, NULL},
    {"sub broadcast", 2, {2, 3}, 1, {3, 0}, 0, autograd_sub, NULL},
    {"mul", 2, {2, 3}, 2, {2, 3}, 0, autograd_mul, NULL},
    {"mul broadcast", 1, {3, 0}, 2, {2, 3}, 0, autograd_mul, NULL},
    {"div", 2, {2, 3}, 2, {2, 3}, 0, autograd_div, NULL},
    {"div broadcast", 2, {2, 3}, 2, {2, 1}, 0, autograd_div, NULL},
    {"mod", 1, {5, 0}, 1, {5, 0}, 0, autograd_mod, NULL},
    {"pow", 2, {2, 3}, 2, {2, 3}, 0, autograd_pow, NULL},
    {"pow scalar exponent", 2, {2, 3}, 0, {0, 0}, 0, autograd_pow, NULL},
    {"maximum", 1, {6, 0}, 1, {6, 0}, 0, autograd_maximum, NULL},
    {"minimum", 1, {6, 0}, 1, {6, 0}, 0, autograd_minimum, NULL},
    {"maximum broadcast", 2, {2, 3}, 1, {3, 0}, 0, autograd_maximum, NULL},
    {"matmul 2d", 2, {2, 3}, 2, {3, 4}, 0, autograd_matmul, NULL},
    {"matmul vector matrix", 1, {3, 0}, 2, {3, 4}, 0, autograd_matmul, NULL},
    {"matmul matrix vector", 2, {2, 3}, 1, {3, 0}, 0, autograd_matmul, NULL},
    {"dot", 1, {4, 0}, 1, {4, 0}, 0, autograd_dot, NULL},
};

static const case_t UNARY_CASES[] = {
    {"neg", 2, {2, 3}, 0, {0, 0}, 0, NULL, autograd_neg},
    {"abs", 2, {2, 3}, 0, {0, 0}, 0.9, NULL, autograd_abs},
    {"log", 2, {2, 3}, 0, {0, 0}, 0, NULL, autograd_log},
    {"exp", 2, {2, 3}, 0, {0, 0}, 0, NULL, autograd_exp},
    {"sqrt", 2, {2, 3}, 0, {0, 0}, 0, NULL, autograd_sqrt},
    {"square", 2, {2, 3}, 0, {0, 0}, 0.9, NULL, autograd_square},
    {"sum axis 0", 2, {2, 3}, 0, {0, 0}, 0, NULL, sum0},
    {"sum axis 1 keepdim", 2, {2, 3}, 0, {0, 0}, 0, NULL, sum1k},
    {"mean axis -1", 2, {2, 3}, 0, {0, 0}, 0, NULL, mean1},
    {"mean axis 0 keepdim", 2, {2, 3}, 0, {0, 0}, 0, NULL, mean0k},
    {"max axis 1", 2, {2, 3}, 0, {0, 0}, 0, NULL, max1},
    {"min axis 0 keepdim", 2, {2, 3}, 0, {0, 0}, 0, NULL, min0k},
    {"transpose", 2, {2, 3}, 0, {0, 0}, 0, NULL, tr},
    {"unsqueeze", 2, {2, 3}, 0, {0, 0}, 0, NULL, unsq},
    {"squeeze", 2, {2, 3}, 0, {0, 0}, 0, NULL, sq_after_unsq},
    {"expand", 1, {3, 0}, 0, {0, 0}, 0, NULL, exp23},
    {"contiguous", 2, {2, 3}, 0, {0, 0}, 0, NULL, autograd_contiguous},
    {"cast", 2, {2, 3}, 0, {0, 0}, 0, NULL, cast64},
};

Test(autograd_backward, binary_operations_match_the_finite_differences)
{
    for (size_t i = 0; i < sizeof(BINARY_CASES) / sizeof(BINARY_CASES[0]); i++)
        check_case(&BINARY_CASES[i]);
}

Test(autograd_backward, unary_operations_and_reductions_match_the_finite_differences)
{
    for (size_t i = 0; i < sizeof(UNARY_CASES) / sizeof(UNARY_CASES[0]); i++)
        check_case(&UNARY_CASES[i]);
}

Test(autograd_backward, sign_gives_no_gradient)
{
    uint64_t n = 3;
    autograd_node_t *x = autograd_leaf(filled(1, &n, -1.0, 1.0, 0.0), true);
    autograd_node_t *s = autograd_sign(x);
    autograd_node_t *root = autograd_sum(s, 0, false);

    cr_assert(autograd_backward(root), "%s", last_error());
    cr_assert_null(x->grad);
    autograd_release(root);
    autograd_release(s);
    autograd_release(x);
}

Test(autograd_backward, max_shares_the_gradient_between_tied_elements)
{
    const double v[4] = {1.0, 3.0, 3.0, 2.0};
    uint64_t n = 4;
    autograd_node_t *x = autograd_leaf(tensor_from_data(v, sizeof(v), 1, &n, DT_FLOAT64), true);
    autograd_node_t *m = autograd_max(x, 0, false);

    cr_assert(autograd_backward(m), "%s", last_error());
    cr_assert_eq(DATA(x->grad)[0], 0.0);
    cr_assert_eq(DATA(x->grad)[1], 0.5);
    cr_assert_eq(DATA(x->grad)[2], 0.5);
    cr_assert_eq(DATA(x->grad)[3], 0.0);
    autograd_release(m);
    autograd_release(x);
}

Test(autograd_backward, maximum_splits_the_gradient_on_a_tie)
{
    const double v[2] = {1.0, 5.0};
    uint64_t n = 2;
    autograd_node_t *a = autograd_leaf(tensor_from_data(v, sizeof(v), 1, &n, DT_FLOAT64), true);
    autograd_node_t *b = autograd_leaf(tensor_from_data(v, sizeof(v), 1, &n, DT_FLOAT64), true);
    autograd_node_t *m = autograd_maximum(a, b);
    autograd_node_t *root = autograd_sum(m, 0, false);

    cr_assert(autograd_backward(root), "%s", last_error());
    cr_assert_eq(DATA(a->grad)[0], 0.5);
    cr_assert_eq(DATA(b->grad)[1], 0.5);
    autograd_release(root);
    autograd_release(m);
    autograd_release(a);
    autograd_release(b);
}

Test(autograd_backward, a_node_used_twice_gets_both_contributions)
{
    const double v[1] = {3.0};
    autograd_node_t *x = autograd_leaf(tensor_from_data(v, sizeof(v), 0, NULL, DT_FLOAT64), true);
    autograd_node_t *sq = autograd_mul(x, x);
    autograd_node_t *f = autograd_add(sq, x);

    cr_assert(autograd_backward(f), "%s", last_error());
    cr_assert_float_eq(DATA(x->grad)[0], 7.0, 1e-12);
    autograd_release(f);
    autograd_release(sq);
    autograd_release(x);
}

Test(autograd_backward, a_diamond_graph_is_visited_once_per_node)
{
    const double v[1] = {2.0};
    autograd_node_t *x = autograd_leaf(tensor_from_data(v, sizeof(v), 0, NULL, DT_FLOAT64), true);
    autograd_node_t *e = autograd_exp(x);
    autograd_node_t *l = autograd_square(e);
    autograd_node_t *r = autograd_neg(e);
    autograd_node_t *f = autograd_add(l, r);

    cr_assert(autograd_backward(f), "%s", last_error());
    cr_assert_float_eq(DATA(x->grad)[0], 2.0 * exp(4.0) - exp(2.0), 1e-9);
    autograd_release(f);
    autograd_release(r);
    autograd_release(l);
    autograd_release(e);
    autograd_release(x);
}

Test(autograd_backward, leaf_gradients_accumulate_and_zero_grad_resets_them)
{
    const double v[1] = {3.0};
    autograd_node_t *x = autograd_leaf(tensor_from_data(v, sizeof(v), 0, NULL, DT_FLOAT64), true);
    autograd_node_t *y = autograd_square(x);

    cr_assert(autograd_backward(y));
    cr_assert(autograd_backward(y));
    cr_assert_float_eq(DATA(x->grad)[0], 12.0, 1e-12);
    autograd_zero_grad(x);
    cr_assert_null(x->grad);
    cr_assert(autograd_backward(y));
    cr_assert_float_eq(DATA(x->grad)[0], 6.0, 1e-12);
    autograd_release(y);
    autograd_release(x);
}

Test(autograd_backward, constants_and_no_grad_parents_get_no_gradient)
{
    const double v[1] = {3.0};
    autograd_node_t *x = autograd_leaf(tensor_from_data(v, sizeof(v), 0, NULL, DT_FLOAT64), true);
    autograd_node_t *c = autograd_constant(5.0, DT_FLOAT64);
    autograd_node_t *y = autograd_mul(x, c);

    cr_assert(autograd_backward(y), "%s", last_error());
    cr_assert_float_eq(DATA(x->grad)[0], 5.0, 1e-12);
    cr_assert_null(c->grad);
    autograd_release(y);
    autograd_release(c);
    autograd_release(x);
}

Test(autograd_backward, the_root_is_checked)
{
    uint64_t n = 3;
    autograd_node_t *x = autograd_leaf(filled(1, &n, 1.0, 1.0, 0.0), true);
    autograd_node_t *c = autograd_leaf(filled(1, &n, 1.0, 1.0, 0.0), false);
    autograd_node_t *s = autograd_sum(c, 0, false);

    cr_assert(!autograd_backward(NULL));
    cr_assert_not_null(strstr(last_error(), "autograd_backward: root is NULL"));
    cr_assert(!autograd_backward(x));
    cr_assert_not_null(strstr(last_error(), "root must be a scalar, it has 3 elements"));
    cr_assert(!autograd_backward(s));
    cr_assert_not_null(strstr(last_error(), "root does not require a gradient"));
    autograd_release(s);
    autograd_release(c);
    autograd_release(x);
}

Test(autograd_backward, collect_lists_each_node_once_by_decreasing_id)
{
    const double v[1] = {2.0};
    autograd_node_t *x = autograd_leaf(tensor_from_data(v, sizeof(v), 0, NULL, DT_FLOAT64), true);
    autograd_node_t *e = autograd_exp(x);
    autograd_node_t *sq = autograd_square(e);
    autograd_node_t *f = autograd_add(sq, e);
    size_t count = 0;
    autograd_node_t **nodes = autograd_collect(f, &count);

    cr_assert_not_null(nodes, "%s", last_error());
    cr_assert_eq(count, 4);
    for (size_t i = 1; i < count; i++)
        cr_assert_gt(nodes[i - 1]->id, nodes[i]->id);
    cr_assert_eq(nodes[0], f);
    cr_assert_eq(nodes[count - 1], x);
    free(nodes);
    cr_assert_null(autograd_collect(NULL, &count));
    cr_assert_eq(count, 0);
    autograd_release(f);
    autograd_release(sq);
    autograd_release(e);
    autograd_release(x);
}

Test(autograd_backward, accumulate_checks_its_arguments_and_converts_the_dtype)
{
    const double v[2] = {1.0, 2.0};
    const float f[2] = {10.0f, 20.0f};
    uint64_t n = 2;
    uint64_t three = 3;
    autograd_node_t *x = autograd_leaf(tensor_from_data(v, sizeof(v), 1, &n, DT_FLOAT64), true);
    tensor_t *ok = tensor_from_data(f, sizeof(f), 1, &n, DT_FLOAT32);
    tensor_t *bad = filled(1, &three, 0.0, 1.0, 0.0);

    cr_assert(!autograd_accumulate(NULL, ok));
    cr_assert(!autograd_accumulate(x, NULL));
    cr_assert(!autograd_accumulate(x, bad));
    cr_assert_not_null(strstr(last_error(), "the gradient must have the shape of the node value"));
    cr_assert(autograd_accumulate(x, ok));
    cr_assert(autograd_accumulate(x, ok));
    cr_assert_eq(tensor_dtype(x->grad), DT_FLOAT64);
    cr_assert_eq(DATA(x->grad)[1], 40.0);
    autograd_zero_grad(NULL);
    tensor_release(ok);
    tensor_release(bad);
    autograd_release(x);
}

Test(autograd_backward, unbroadcast_sums_the_broadcast_axes)
{
    uint64_t shape[3] = {2, 3, 4};
    tensor_t *g = tensor_ones(3, shape, DT_FLOAT64);
    tensor_t *row = autograd_unbroadcast(g, 1, (uint64_t[1]){4});
    tensor_t *col = autograd_unbroadcast(g, 3, (uint64_t[3]){2, 1, 4});
    tensor_t *same = autograd_unbroadcast(g, 3, shape);

    cr_assert_eq(tensor_ndim(row), 1);
    cr_assert_eq(DATA(row)[0], 6.0);
    cr_assert_eq(tensor_shape(col)[1], 1);
    cr_assert_eq(DATA(col)[0], 3.0);
    cr_assert_eq(tensor_numel(same), 24);
    tensor_release(g);
    tensor_release(row);
    tensor_release(col);
    tensor_release(same);
}

/* ----- un petit réseau : sigmoid(x W + b), puis la perte MSE ----- */

/* Valeur de la perte calculée sans graphe, pour la différence finie. */
static double network_loss(const tensor_t *x, const tensor_t *w, const tensor_t *b, const tensor_t *y)
{
    tensor_t *product = tensor_matmul(x, w);
    tensor_t *z = tensor_add_broadcast(product, b);
    tensor_t *a = activation_sigmoid(z);
    tensor_t *loss = loss_mse(a, y, REDUCTION_MEAN);
    double value = DATA(loss)[0];

    tensor_release(product);
    tensor_release(z);
    tensor_release(a);
    tensor_release(loss);
    return value;
}

Test(autograd_backward, a_small_network_with_fused_nodes_matches_the_finite_differences)
{
    const double h = 1e-6;
    uint64_t xs[2] = {4, 3};
    uint64_t ws[2] = {3, 2};
    uint64_t bs = 2;
    uint64_t ys[2] = {4, 2};
    tensor_t *x = filled(2, xs, 0.1, 0.17, 0.0);
    tensor_t *w = filled(2, ws, -0.4, 0.23, 0.0);
    tensor_t *b = filled(1, &bs, 0.05, 0.1, 0.0);
    tensor_t *y = filled(2, ys, 0.2, 0.09, 0.0);
    autograd_node_t *nx = autograd_leaf(tensor_clone(x), false);
    autograd_node_t *nw = autograd_leaf(tensor_clone(w), true);
    autograd_node_t *nb = autograd_leaf(tensor_clone(b), true);
    autograd_node_t *ny = autograd_leaf(tensor_clone(y), false);
    autograd_node_t *product = autograd_matmul(nx, nw);
    autograd_node_t *z = autograd_add(product, nb);
    autograd_node_t *a = autograd_sigmoid(z);
    autograd_node_t *loss = autograd_loss_mse(a, ny, REDUCTION_MEAN);

    cr_assert_not_null(loss, "%s", last_error());
    cr_assert(autograd_backward(loss), "%s", last_error());
    for (size_t i = 0; i < 6; i++){
        tensor_t *up = tensor_clone(w);
        tensor_t *dn = tensor_clone(w);

        DATA(up)[i] += h;
        DATA(dn)[i] -= h;
        cr_assert_float_eq(DATA(nw->grad)[i],
                           (network_loss(x, up, b, y) - network_loss(x, dn, b, y)) / (2.0 * h),
                           1e-6, "w[%zu]", i);
        tensor_release(up);
        tensor_release(dn);
    }
    cr_assert_eq(tensor_numel(nb->grad), 2);
    cr_assert_null(nx->grad);
    autograd_release(loss);
    autograd_release(a);
    autograd_release(z);
    autograd_release(product);
    autograd_release(ny);
    autograd_release(nb);
    autograd_release(nw);
    autograd_release(nx);
    tensor_release(x);
    tensor_release(w);
    tensor_release(b);
    tensor_release(y);
}
