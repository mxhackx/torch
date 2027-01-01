/*
** EPITECH PROJECT, 2026
** tensor_backend
** File description:
** autograd fused operations (activations and losses) unit tests
*/
#include "main.h"
#include "../../src/autograd/include/proto.h"
#include "../../src/activation/include/proto.h"
#include "../../src/loss/include/proto.h"
#include <criterion/criterion.h>
#include <math.h>
#include <string.h>

#define DATA(t) ((double *)tensor_data((tensor_t *)(t)))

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

static autograd_node_t *leaf(const double *data, uint8_t ndim, const uint64_t *shape, bool grad)
{
    autograd_node_t *n = autograd_leaf(make(data, ndim, shape), grad);

    cr_assert_not_null(n, "%s", last_error());
    return n;
}

static autograd_node_t *vec(const double *data, uint64_t n, bool grad)
{
    return leaf(data, 1, &n, grad);
}

static const double X[4] = {-1.5, -0.3, 0.4, 2.0};
static const double Y[4] = {0.5, -0.2, 1.0, 1.5};

/* Donne à un nœud un gradient amont, puis lit la contribution d'un parent. */
static tensor_t *contribution(autograd_node_t *node, tensor_t *upstream, size_t parent)
{
    autograd_fused_rule_t rule = autograd_fused_rule(node->op);
    tensor_t *out = (tensor_t *)1;

    cr_assert_not_null(rule, "op %d has no rule", (int)node->op);
    node->grad = upstream;
    cr_assert(rule(node, parent, &out), "%s", last_error());
    return out;
}

Test(autograd_fused, every_fused_op_has_a_rule_and_the_others_have_none)
{
    for (int op = AG_LEAF; op < AG_COUNT; op++){
        if (op <= AG_CAST)
            cr_assert_null(autograd_fused_rule((autograd_op_t)op), "op %d", op);
        else
            cr_assert_not_null(autograd_fused_rule((autograd_op_t)op), "op %d", op);
    }
    cr_assert_null(autograd_fused_rule(AG_COUNT));
    cr_assert_null(autograd_fused_rule((autograd_op_t)-1));
    cr_assert_eq(AG_COUNT - AG_CAST - 1, 38);
}

Test(autograd_fused, an_activation_records_its_value_op_and_parent)
{
    autograd_node_t *x = vec(X, 4, true);
    autograd_node_t *y = autograd_relu(x);
    tensor_t *expected = activation_relu(x->value);

    cr_assert_not_null(y, "%s", last_error());
    cr_assert_eq(y->op, AG_RELU);
    cr_assert_eq(y->nparents, 1);
    cr_assert_eq(y->parents[0], x);
    cr_assert(y->requires_grad);
    for (size_t i = 0; i < 4; i++)
        cr_assert_eq(DATA(y->value)[i], DATA(expected)[i]);
    tensor_release(expected);
    autograd_release(y);
    autograd_release(x);
}

Test(autograd_fused, an_activation_with_alpha_stores_it_as_a_constant_parent)
{
    autograd_node_t *x = vec(X, 4, true);
    autograd_node_t *y = autograd_leaky_relu(x, 0.25);
    autograd_node_t *e = autograd_elu(x, 0.5);

    cr_assert_not_null(y, "%s", last_error());
    cr_assert_eq(y->op, AG_LEAKY_RELU);
    cr_assert_eq(y->nparents, 2);
    cr_assert_eq(tensor_ndim(y->parents[1]->value), 0);
    cr_assert_eq(DATA(y->parents[1]->value)[0], 0.25);
    cr_assert(!y->parents[1]->requires_grad);
    cr_assert_float_eq(DATA(y->value)[0], -1.5 * 0.25, 1e-12);
    cr_assert_eq(e->op, AG_ELU);
    cr_assert_eq(DATA(e->parents[1]->value)[0], 0.5);
    autograd_release(y);
    autograd_release(e);
    autograd_release(x);
}

Test(autograd_fused, all_activation_wrappers_call_their_function)
{
    autograd_node_t *x = vec(X, 4, true);
    autograd_node_t *nodes[7] = {autograd_identity(x), autograd_sigmoid(x), autograd_tanh(x),
                                 autograd_gelu(x), autograd_softmax(x), autograd_log_softmax(x),
                                 autograd_leaky_relu(x, 0.1)};
    tensor_t *refs[7] = {activation_identity(x->value), activation_sigmoid(x->value),
                         activation_tanh(x->value), activation_gelu(x->value),
                         activation_softmax(x->value), activation_log_softmax(x->value),
                         activation_leaky_relu(x->value, 0.1)};

    for (int k = 0; k < 7; k++){
        cr_assert_not_null(nodes[k], "%d: %s", k, last_error());
        for (size_t i = 0; i < 4; i++)
            cr_assert_eq(DATA(nodes[k]->value)[i], DATA(refs[k])[i], "%d", k);
        autograd_release(nodes[k]);
        tensor_release(refs[k]);
    }
    autograd_release(x);
}

Test(autograd_fused, no_grad_mode_or_a_constant_input_gives_a_plain_leaf)
{
    autograd_node_t *x = vec(X, 4, true);
    autograd_node_t *c = vec(X, 4, false);
    autograd_node_t *a = autograd_sigmoid(c);
    autograd_node_t *b;
    autograd_node_t *l;

    cr_assert_eq(a->op, AG_LEAF);
    autograd_set_grad_enabled(false);
    b = autograd_leaky_relu(x, 0.1);
    l = autograd_loss_mse(x, c, REDUCTION_MEAN);
    autograd_set_grad_enabled(true);
    cr_assert_eq(b->op, AG_LEAF);
    cr_assert_eq(b->nparents, 0);
    cr_assert_eq(l->op, AG_LEAF);
    autograd_release(a);
    autograd_release(b);
    autograd_release(l);
    autograd_release(x);
    autograd_release(c);
}

Test(autograd_fused, a_loss_records_value_reduction_and_parents)
{
    autograd_node_t *p = vec(X, 4, true);
    autograd_node_t *t = vec(Y, 4, false);
    autograd_node_t *l = autograd_loss_mse(p, t, REDUCTION_SUM);
    tensor_t *expected = loss_mse(p->value, t->value, REDUCTION_SUM);

    cr_assert_not_null(l, "%s", last_error());
    cr_assert_eq(l->op, AG_LOSS_MSE);
    cr_assert_eq(l->nparents, 2);
    cr_assert_eq(l->naxes, 1);
    cr_assert_eq(l->axes[0], REDUCTION_SUM);
    cr_assert_eq(DATA(l->value)[0], DATA(expected)[0]);
    tensor_release(expected);
    autograd_release(l);
    autograd_release(t);
    autograd_release(p);
}

Test(autograd_fused, losses_with_parameters_store_them_after_the_operands)
{
    const double w[4] = {1.0, 2.0, 0.5, 3.0};
    const double p[4] = {0.9, 0.2, 0.6, 0.35};
    const double b[4] = {1.0, 0.0, 1.0, 0.0};
    autograd_node_t *pred = vec(p, 4, true);
    autograd_node_t *tgt = vec(b, 4, false);
    autograd_node_t *wn = vec(w, 4, false);
    autograd_node_t *huber = autograd_loss_huber(pred, tgt, 0.3, REDUCTION_MEAN);
    autograd_node_t *focal = autograd_loss_focal(pred, tgt, 0.25, 2.0, REDUCTION_SUM);
    autograd_node_t *wm = autograd_loss_weighted_mse(pred, tgt, wn, REDUCTION_MEAN);
    autograd_node_t *rmse = autograd_loss_rmse(pred, tgt);
    autograd_node_t *dice = autograd_loss_dice(pred, tgt, 1.0);
    autograd_node_t *con = autograd_loss_contrastive(pred, tgt, 1.0, 2.0);
    autograd_node_t *cos = autograd_loss_cosine_embedding(pred, tgt, -1, 0.0);

    cr_assert_eq(huber->nparents, 3);
    cr_assert_eq(DATA(huber->parents[2]->value)[0], 0.3);
    cr_assert_eq(focal->nparents, 4);
    cr_assert_eq(DATA(focal->parents[3]->value)[0], 2.0);
    cr_assert_eq(wm->nparents, 3);
    cr_assert_eq(wm->parents[2], wn);
    cr_assert_eq(rmse->nparents, 2);
    cr_assert_eq(rmse->naxes, 0);
    cr_assert_eq(dice->nparents, 3);
    cr_assert_eq(con->nparents, 4);
    cr_assert_eq(cos->nparents, 4);
    cr_assert_eq(DATA(cos->parents[2]->value)[0], -1.0);
    autograd_release(huber);
    autograd_release(focal);
    autograd_release(wm);
    autograd_release(rmse);
    autograd_release(dice);
    autograd_release(con);
    autograd_release(cos);
    autograd_release(wn);
    autograd_release(tgt);
    autograd_release(pred);
}

Test(autograd_fused, a_triplet_has_three_operands_and_a_margin)
{
    const double a[2] = {0.0, 0.0};
    const double p[2] = {1.0, 0.0};
    const double n[2] = {0.0, 1.5};
    autograd_node_t *na = vec(a, 2, true);
    autograd_node_t *np = vec(p, 2, true);
    autograd_node_t *nn = vec(n, 2, true);
    autograd_node_t *t = autograd_loss_triplet(na, np, nn, 1.0);

    cr_assert_not_null(t, "%s", last_error());
    cr_assert_eq(t->op, AG_LOSS_TRIPLET);
    cr_assert_eq(t->nparents, 4);
    cr_assert_float_eq(DATA(t->value)[0], 0.5, 1e-12);
    autograd_release(t);
    autograd_release(na);
    autograd_release(np);
    autograd_release(nn);
}

Test(autograd_fused, null_operands_and_invalid_arguments_are_refused)
{
    autograd_node_t *x = vec(X, 4, true);
    autograd_node_t *t = vec(Y, 4, false);

    cr_assert_null(autograd_relu(NULL));
    cr_assert_not_null(strstr(last_error(), "autograd_relu: operand is NULL"));
    cr_assert_null(autograd_elu(NULL, 1.0));
    cr_assert_not_null(strstr(last_error(), "autograd_elu: operand 0 is NULL"));
    cr_assert_null(autograd_loss_mse(x, NULL, REDUCTION_MEAN));
    cr_assert_not_null(strstr(last_error(), "autograd_loss_mse: operand 1 is NULL"));
    cr_assert_null(autograd_loss_mse(x, t, 9));
    cr_assert_not_null(strstr(last_error(), "loss_mse: reduction 9 is invalid"));
    cr_assert_null(autograd_leaky_relu(x, NAN));
    cr_assert_not_null(strstr(last_error(), "alpha must be finite"));
    cr_assert_null(autograd_loss_huber(x, t, -1.0, REDUCTION_MEAN));
    cr_assert_not_null(strstr(last_error(), "loss_huber: delta"));
    autograd_release(x);
    autograd_release(t);
}

Test(autograd_fused, an_elementwise_rule_multiplies_the_derivative_by_the_upstream_gradient)
{
    const double up[4] = {1.0, 2.0, 3.0, 4.0};
    uint64_t n = 4;
    autograd_node_t *x = vec(X, 4, true);
    autograd_node_t *y = autograd_sigmoid(x);
    tensor_t *d = activation_sigmoid_grad(x->value);
    tensor_t *out = contribution(y, make(up, 1, &n), 0);

    for (size_t i = 0; i < 4; i++)
        cr_assert_float_eq(DATA(out)[i], DATA(d)[i] * up[i], 1e-12);
    tensor_release(out);
    tensor_release(d);
    autograd_release(y);
    autograd_release(x);
}

Test(autograd_fused, a_parameterised_activation_rule_uses_its_constant)
{
    const double up[4] = {1.0, 1.0, 1.0, 1.0};
    uint64_t n = 4;
    autograd_node_t *x = vec(X, 4, true);
    autograd_node_t *y = autograd_leaky_relu(x, 0.25);
    tensor_t *out = contribution(y, make(up, 1, &n), 0);
    tensor_t *none = (tensor_t *)1;

    cr_assert_eq(DATA(out)[0], 0.25);
    cr_assert_eq(DATA(out)[3], 1.0);
    cr_assert(autograd_fused_rule(AG_LEAKY_RELU)(y, 1, &none));
    cr_assert_null(none);
    tensor_release(out);
    autograd_release(y);
    autograd_release(x);
}

Test(autograd_fused, the_softmax_rule_is_the_jacobian_vector_product)
{
    const double up[4] = {0.3, -0.2, 0.7, 1.0};
    uint64_t n = 4;
    autograd_node_t *x = vec(X, 4, true);
    autograd_node_t *y = autograd_softmax(x);
    tensor_t *u = make(up, 1, &n);
    tensor_t *ref = activation_softmax_grad(x->value, u);
    tensor_t *out = contribution(y, u, 0);

    for (size_t i = 0; i < 4; i++)
        cr_assert_eq(DATA(out)[i], DATA(ref)[i]);
    tensor_release(out);
    tensor_release(ref);
    autograd_release(y);
    autograd_release(x);
}

Test(autograd_fused, a_mean_loss_rule_scales_the_gradient_by_the_upstream_scalar)
{
    const double up = 3.0;
    autograd_node_t *p = vec(X, 4, true);
    autograd_node_t *t = vec(Y, 4, false);
    autograd_node_t *l = autograd_loss_mse(p, t, REDUCTION_MEAN);
    tensor_t *ref = loss_mse_grad(p->value, t->value, REDUCTION_MEAN);
    tensor_t *out = contribution(l, make(&up, 0, NULL), 0);
    tensor_t *target = (tensor_t *)1;

    cr_assert_eq(tensor_ndim(out), 1);
    for (size_t i = 0; i < 4; i++)
        cr_assert_float_eq(DATA(out)[i], 3.0 * DATA(ref)[i], 1e-12);
    cr_assert(autograd_fused_rule(AG_LOSS_MSE)(l, 1, &target));
    cr_assert_null(target);
    tensor_release(out);
    tensor_release(ref);
    autograd_release(l);
    autograd_release(t);
    autograd_release(p);
}

Test(autograd_fused, a_rowwise_loss_without_reduction_broadcasts_the_upstream_over_the_classes)
{
    const double scores[6] = {2.0, 1.0, 0.1, 0.5, 2.5, 0.3};
    const int64_t lab[2] = {0, 1};
    const double up[2] = {2.0, 10.0};
    uint64_t shape[2] = {2, 3};
    uint64_t two = 2;
    autograd_node_t *p = leaf(scores, 2, shape, true);
    autograd_node_t *t = autograd_leaf(tensor_from_data(lab, sizeof(lab), 1, &two, DT_INT64), false);
    autograd_node_t *l = autograd_loss_cross_entropy(p, t, REDUCTION_NONE);
    tensor_t *ref = loss_cross_entropy_grad(p->value, t->value, REDUCTION_NONE);
    tensor_t *out = contribution(l, make(up, 1, &two), 0);

    cr_assert_eq(tensor_ndim(out), 2);
    for (size_t r = 0; r < 2; r++)
        for (size_t c = 0; c < 3; c++)
            cr_assert_float_eq(DATA(out)[r * 3 + c], up[r] * DATA(ref)[r * 3 + c], 1e-12);
    tensor_release(out);
    tensor_release(ref);
    autograd_release(l);
    autograd_release(t);
    autograd_release(p);
}

Test(autograd_fused, a_weighted_loss_gives_no_gradient_to_its_weights)
{
    const double w[4] = {1.0, 2.0, 0.5, 3.0};
    const double up = 1.0;
    autograd_node_t *p = vec(X, 4, true);
    autograd_node_t *t = vec(Y, 4, false);
    autograd_node_t *wn = vec(w, 4, true);
    autograd_node_t *l = autograd_loss_weighted_mse(p, t, wn, REDUCTION_SUM);
    tensor_t *ref = loss_weighted_mse_grad(p->value, t->value, wn->value, REDUCTION_SUM);
    tensor_t *out = contribution(l, make(&up, 0, NULL), 0);
    tensor_t *none = (tensor_t *)1;

    for (size_t i = 0; i < 4; i++)
        cr_assert_float_eq(DATA(out)[i], DATA(ref)[i], 1e-12);
    cr_assert(autograd_fused_rule(AG_LOSS_WEIGHTED_MSE)(l, 2, &none));
    cr_assert_null(none);
    tensor_release(out);
    tensor_release(ref);
    autograd_release(l);
    autograd_release(wn);
    autograd_release(t);
    autograd_release(p);
}

Test(autograd_fused, the_triplet_rule_gives_each_input_its_own_row_in_its_own_shape)
{
    const double base[3][2] = {{0.2, -0.1}, {1.0, 0.4}, {0.3, 0.9}};
    const double up = 2.0;
    uint64_t two = 2;
    autograd_node_t *in[3];
    autograd_node_t *t;
    tensor_t *ref;
    tensor_t *out;
    tensor_t *none = (tensor_t *)1;

    for (int i = 0; i < 3; i++)
        in[i] = leaf(base[i], 1, &two, true);
    t = autograd_loss_triplet(in[0], in[1], in[2], 1.0);
    ref = loss_triplet_grad(in[0]->value, in[1]->value, in[2]->value, 1.0);
    t->grad = make(&up, 0, NULL);
    for (size_t k = 0; k < 3; k++){
        cr_assert(autograd_fused_rule(AG_LOSS_TRIPLET)(t, k, &out), "%s", last_error());
        cr_assert_eq(tensor_ndim(out), 1);
        cr_assert_eq(tensor_shape(out)[0], 2);
        for (size_t i = 0; i < 2; i++)
            cr_assert_float_eq(DATA(out)[i], 2.0 * DATA(ref)[k * 2 + i], 1e-12);
        tensor_release(out);
    }
    cr_assert(autograd_fused_rule(AG_LOSS_TRIPLET)(t, 3, &none));
    cr_assert_null(none);
    tensor_release(ref);
    autograd_release(t);
    for (int i = 0; i < 3; i++)
        autograd_release(in[i]);
}

Test(autograd_fused, a_rule_without_an_upstream_gradient_fails_with_a_clear_message)
{
    autograd_node_t *p = vec(X, 4, true);
    autograd_node_t *t = vec(Y, 4, false);
    autograd_node_t *l = autograd_loss_mae(p, t, REDUCTION_MEAN);
    tensor_t *out = NULL;

    cr_assert_not_null(l, "%s", last_error());
    cr_assert(!autograd_fused_rule(AG_LOSS_MAE)(l, 0, &out));
    cr_assert_not_null(strstr(last_error(), "the upstream gradient of the node is missing"));
    autograd_release(l);
    autograd_release(t);
    autograd_release(p);
}

Test(autograd_fused, a_rule_matches_the_finite_differences_of_its_loss)
{
    const double h = 1e-7;
    const double up = 1.0;
    autograd_node_t *p = vec(X, 4, true);
    autograd_node_t *t = vec(Y, 4, false);
    autograd_node_t *l = autograd_loss_log_cosh(p, t, REDUCTION_MEAN);
    tensor_t *out = contribution(l, make(&up, 0, NULL), 0);

    for (size_t i = 0; i < 4; i++){
        double a[4];
        double b[4];
        uint64_t n = 4;
        tensor_t *ta;
        tensor_t *tb;
        tensor_t *va;
        tensor_t *vb;

        memcpy(a, X, sizeof(a));
        memcpy(b, X, sizeof(b));
        a[i] += h;
        b[i] -= h;
        ta = make(a, 1, &n);
        tb = make(b, 1, &n);
        va = loss_log_cosh(ta, t->value, REDUCTION_MEAN);
        vb = loss_log_cosh(tb, t->value, REDUCTION_MEAN);
        cr_assert_float_eq(DATA(out)[i], (DATA(va)[0] - DATA(vb)[0]) / (2.0 * h), 1e-5);
        tensor_release(ta);
        tensor_release(tb);
        tensor_release(va);
        tensor_release(vb);
    }
    tensor_release(out);
    autograd_release(l);
    autograd_release(t);
    autograd_release(p);
}
