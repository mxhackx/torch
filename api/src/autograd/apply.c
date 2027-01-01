/**
 * @file
 * @brief Choix de la règle de rétropropagation d'un nœud et application à ses parents.
 */
#include "main.h"

/**
 * @brief Donne la règle d'une opération.
 * @param op Opération d'un nœud.
 * @return La règle de sa famille, ou celle de l'opération fusionnée.
 */
static autograd_rule_t rule_of(autograd_op_t op)
{
    switch (op){
    case AG_ADD: case AG_SUB: case AG_MUL: case AG_DIV: case AG_MOD:
        return autograd_rule_arith;
    case AG_POW: case AG_MAXIMUM: case AG_MINIMUM:
        return autograd_rule_extrema;
    case AG_NEG: case AG_ABS: case AG_LOG: case AG_EXP: case AG_SQRT:
        return autograd_rule_unary;
    case AG_SQUARE: case AG_SIGN: case AG_MATMUL: case AG_DOT:
        return autograd_rule_product;
    case AG_SUM: case AG_MEAN: case AG_MAX: case AG_MIN:
        return autograd_rule_reduce;
    case AG_TRANSPOSE: case AG_UNSQUEEZE: case AG_SQUEEZE: case AG_EXPAND:
        return autograd_rule_shape;
    case AG_CONTIGUOUS: case AG_CAST:
        return autograd_rule_copy;
    default:
        return autograd_fused_rule(op);
    }
}

/**
 * @brief Ajoute au gradient d'un parent la contribution d'un nœud.
 * @param node Nœud dont on rétropropage.
 * @param parent Indice du parent.
 * @param rule Règle du nœud.
 * @return true en cas de succès, false sinon (set_error).
 */
static bool feed_parent(const autograd_node_t *node, size_t parent, autograd_rule_t rule)
{
    tensor_t *contribution = NULL;
    bool ok;

    if (!node->parents[parent]->requires_grad)
        return true;
    if (!rule(node, parent, &contribution))
        return false;
    if (!contribution)
        return true;
    ok = autograd_accumulate(node->parents[parent], contribution);
    tensor_release(contribution);
    return ok;
}

/**
 * @brief Rétropropage un nœud : ajoute sa contribution au gradient de ses parents.
 * @param node Nœud dont le gradient amont est connu, NULL refusé.
 * @return true en cas de succès, false sinon (set_error).
 * @note Une feuille n'a rien à rétropropager. Un parent qui ne demande pas de
 * gradient est ignoré.
 */
bool autograd_apply_rule(autograd_node_t *node)
{
    autograd_rule_t rule;

    if (!node){
        set_error("autograd_apply_rule: node is NULL");
        return false;
    }
    if (node->op == AG_LEAF)
        return true;
    rule = rule_of(node->op);
    if (!rule){
        set_error("autograd_apply_rule: op %d has no backpropagation rule", (int)node->op);
        return false;
    }
    for (size_t i = 0; i < node->nparents; i++){
        if (!feed_parent(node, i, rule))
            return false;
    }
    return true;
}
