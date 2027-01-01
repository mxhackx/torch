/**
 * @file
 * @brief Règles de rétropropagation de pow, maximum et minimum.
 */
#include "main.h"

/** @brief Valeur du parent `i` du nœud. */
#define PARENT(node, i) ((node)->parents[i]->value)

/**
 * @brief Règle de pow : g b a^(b-1) pour la base, g a^b log(a) pour l'exposant.
 * @param node Nœud a ^ b.
 * @param parent Parent (0 : base, 1 : exposant).
 * @param out Reçoit la contribution.
 * @return true en cas de succès, false sinon (set_error).
 */
static bool pow_rule(const autograd_node_t *node, size_t parent, tensor_t **out)
{
    tensor_t *one = autograd_scalar_like(PARENT(node, 1), 1.0);
    tensor_t *bm1 = one ? tensor_sub_broadcast(PARENT(node, 1), one) : NULL;
    tensor_t *t;

    if (parent == 0){
        t = bm1 ? tensor_pow_broadcast(PARENT(node, 0), bm1) : NULL;
        t = ag_consume_mul(t, PARENT(node, 1));
    } else {
        t = ag_consume_mul(tensor_log(PARENT(node, 0)), node->value);
    }
    t = ag_consume_mul(t, node->grad);
    tensor_release(one);
    tensor_release(bm1);
    return autograd_rule_finish(PARENT(node, parent), t, out);
}

/**
 * @brief Poids de a dans un maximum ou un minimum : 1 s'il gagne, 1/2 à égalité.
 * @param node Nœud maximum ou minimum.
 * @return Un tenseur de la forme diffusée de a et b, dans le dtype du gradient, ou NULL.
 */
static tensor_t *weights(const autograd_node_t *node)
{
    tensor_t *va = NULL;
    tensor_t *vb = NULL;
    tensor_t *wins;
    tensor_t *ties;
    tensor_t *half;
    tensor_t *w = NULL;

    if (!tensor_broadcast(PARENT(node, 0), PARENT(node, 1), &va, &vb))
        return NULL;
    wins = node->op == AG_MAXIMUM ? tensor_greater(va, vb) : tensor_less(va, vb);
    ties = tensor_equal(va, vb);
    wins = ag_consume_cast(wins, tensor_dtype(node->grad));
    ties = ag_consume_cast(ties, tensor_dtype(node->grad));
    half = ag_scaled(ties, 0.5);
    w = wins && half ? tensor_add_broadcast(wins, half) : NULL;
    tensor_release(wins);
    tensor_release(ties);
    tensor_release(half);
    tensor_release(va);
    tensor_release(vb);
    return w;
}

/**
 * @brief Règle de maximum et minimum : le gradient va à l'opérande gagnant.
 * @param node Nœud maximum ou minimum.
 * @param parent Parent (0 ou 1).
 * @param out Reçoit la contribution.
 * @return true en cas de succès, false sinon (set_error).
 * @note À égalité, chaque opérande reçoit la moitié du gradient.
 */
static bool pick_rule(const autograd_node_t *node, size_t parent, tensor_t **out)
{
    tensor_t *w = weights(node);
    tensor_t *one;
    tensor_t *rest;
    tensor_t *t;

    if (parent == 1 && w){
        one = autograd_scalar_like(w, 1.0);
        rest = one ? tensor_sub_broadcast(one, w) : NULL;
        tensor_release(one);
        tensor_release(w);
        w = rest;
    }
    t = w ? tensor_mul_broadcast(node->grad, w) : NULL;
    tensor_release(w);
    return autograd_rule_finish(PARENT(node, parent), t, out);
}

/**
 * @brief Règle de rétropropagation de pow, maximum et minimum.
 * @param node Nœud pow, maximum ou minimum.
 * @param parent Parent (0 ou 1) dont on veut la contribution.
 * @param out Reçoit la contribution, de la forme du parent.
 * @return true en cas de succès, false sinon (set_error).
 */
bool autograd_rule_extrema(const autograd_node_t *node, size_t parent, tensor_t **out)
{
    return node->op == AG_POW ? pow_rule(node, parent, out) : pick_rule(node, parent, out);
}
