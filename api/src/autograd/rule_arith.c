/**
 * @file
 * @brief Règles de rétropropagation de l'arithmétique : add, sub, mul, div, mod.
 */
#include "main.h"

/** @brief Valeur du parent `i` du nœud. */
#define PARENT(node, i) ((node)->parents[i]->value)

/**
 * @brief Règle de add : le gradient amont va aux deux parents.
 * @param node Nœud a + b.
 * @param parent Parent (0 ou 1).
 * @param out Reçoit la contribution.
 * @return true en cas de succès, false sinon (set_error).
 */
static bool add_rule(const autograd_node_t *node, size_t parent, tensor_t **out)
{
    return autograd_rule_finish(PARENT(node, parent), tensor_contiguous(node->grad), out);
}

/**
 * @brief Règle de sub : +g pour a, -g pour b.
 * @param node Nœud a - b.
 * @param parent Parent (0 ou 1).
 * @param out Reçoit la contribution.
 * @return true en cas de succès, false sinon (set_error).
 */
static bool sub_rule(const autograd_node_t *node, size_t parent, tensor_t **out)
{
    if (parent == 0)
        return add_rule(node, parent, out);
    return autograd_rule_finish(PARENT(node, 1), tensor_neg(node->grad), out);
}

/**
 * @brief Règle de mul : g fois l'autre opérande.
 * @param node Nœud a * b.
 * @param parent Parent (0 ou 1).
 * @param out Reçoit la contribution.
 * @return true en cas de succès, false sinon (set_error).
 */
static bool mul_rule(const autograd_node_t *node, size_t parent, tensor_t **out)
{
    return autograd_rule_finish(PARENT(node, parent),
                                tensor_mul_broadcast(node->grad, PARENT(node, 1 - parent)), out);
}

/**
 * @brief Règle de div : g / b pour a, -g a / b² pour b.
 * @param node Nœud a / b.
 * @param parent Parent (0 ou 1).
 * @param out Reçoit la contribution.
 * @return true en cas de succès, false sinon (set_error).
 * @note -g a / b² s'écrit -g (a / b) / b, avec a / b déjà calculé dans node->value.
 */
static bool div_rule(const autograd_node_t *node, size_t parent, tensor_t **out)
{
    tensor_t *t;

    if (parent == 0)
        return autograd_rule_finish(PARENT(node, 0),
                                    tensor_div_broadcast(node->grad, PARENT(node, 1)), out);
    t = ag_consume_div(tensor_mul_broadcast(node->grad, node->value), PARENT(node, 1));
    return autograd_rule_finish(PARENT(node, 1), ag_consume_neg(t), out);
}

/**
 * @brief Règle de mod (fmod) : g pour a, -g trunc(a / b) pour b.
 * @param node Nœud a % b.
 * @param parent Parent (0 ou 1).
 * @param out Reçoit la contribution.
 * @return true en cas de succès, false sinon (set_error).
 * @note trunc(a / b) vaut (a - (a % b)) / b : pas besoin de fonction tronquer.
 */
static bool mod_rule(const autograd_node_t *node, size_t parent, tensor_t **out)
{
    tensor_t *q;

    if (parent == 0)
        return add_rule(node, parent, out);
    q = ag_consume_div(tensor_sub_broadcast(PARENT(node, 0), node->value), PARENT(node, 1));
    q = ag_consume_mul(q, node->grad);
    return autograd_rule_finish(PARENT(node, 1), ag_consume_neg(q), out);
}

/**
 * @brief Règle de rétropropagation de l'arithmétique.
 * @param node Nœud add, sub, mul, div ou mod.
 * @param parent Parent (0 ou 1) dont on veut la contribution.
 * @param out Reçoit la contribution, de la forme du parent.
 * @return true en cas de succès, false sinon (set_error).
 */
bool autograd_rule_arith(const autograd_node_t *node, size_t parent, tensor_t **out)
{
    switch (node->op){
    case AG_ADD: return add_rule(node, parent, out);
    case AG_SUB: return sub_rule(node, parent, out);
    case AG_MUL: return mul_rule(node, parent, out);
    case AG_DIV: return div_rule(node, parent, out);
    default: return mod_rule(node, parent, out);
    }
}
