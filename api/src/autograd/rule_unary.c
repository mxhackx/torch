/**
 * @file
 * @brief Règles de rétropropagation des fonctions : neg, abs, log, exp, sqrt.
 */
#include "main.h"

/** @brief Valeur du parent 0 du nœud. */
#define INPUT(node) ((node)->parents[0]->value)

/**
 * @brief Règle de neg : -g.
 * @param node Nœud -a.
 * @param out Reçoit la contribution.
 * @return true en cas de succès, false sinon (set_error).
 */
static bool neg_rule(const autograd_node_t *node, tensor_t **out)
{
    return autograd_rule_finish(INPUT(node), tensor_neg(node->grad), out);
}

/**
 * @brief Règle de abs : g signe(a).
 * @param node Nœud |a|.
 * @param out Reçoit la contribution.
 * @return true en cas de succès, false sinon (set_error).
 */
static bool abs_rule(const autograd_node_t *node, tensor_t **out)
{
    return autograd_rule_finish(INPUT(node),
                                ag_consume_mul(tensor_sign(INPUT(node)), node->grad), out);
}

/**
 * @brief Règle de log : g / a.
 * @param node Nœud log(a).
 * @param out Reçoit la contribution.
 * @return true en cas de succès, false sinon (set_error).
 */
static bool log_rule(const autograd_node_t *node, tensor_t **out)
{
    return autograd_rule_finish(INPUT(node), tensor_div_broadcast(node->grad, INPUT(node)), out);
}

/**
 * @brief Règle de exp : g exp(a), soit g fois la valeur du nœud.
 * @param node Nœud exp(a).
 * @param out Reçoit la contribution.
 * @return true en cas de succès, false sinon (set_error).
 */
static bool exp_rule(const autograd_node_t *node, tensor_t **out)
{
    return autograd_rule_finish(INPUT(node), tensor_mul_broadcast(node->grad, node->value), out);
}

/**
 * @brief Règle de sqrt : g / (2 sqrt(a)), soit g divisé par deux fois la valeur du nœud.
 * @param node Nœud sqrt(a).
 * @param out Reçoit la contribution.
 * @return true en cas de succès, false sinon (set_error).
 */
static bool sqrt_rule(const autograd_node_t *node, tensor_t **out)
{
    tensor_t *twice = ag_scaled(node->value, 2.0);
    tensor_t *t = twice ? tensor_div_broadcast(node->grad, twice) : NULL;

    tensor_release(twice);
    return autograd_rule_finish(INPUT(node), t, out);
}

/**
 * @brief Règle de rétropropagation des fonctions neg, abs, log, exp et sqrt.
 * @param node Nœud de l'une de ces opérations (un seul parent).
 * @param parent Parent dont on veut la contribution (0).
 * @param out Reçoit la contribution, de la forme du parent.
 * @return true en cas de succès, false sinon (set_error).
 */
bool autograd_rule_unary(const autograd_node_t *node, size_t parent, tensor_t **out)
{
    (void)parent;
    switch (node->op){
    case AG_NEG: return neg_rule(node, out);
    case AG_ABS: return abs_rule(node, out);
    case AG_LOG: return log_rule(node, out);
    case AG_EXP: return exp_rule(node, out);
    default: return sqrt_rule(node, out);
    }
}
