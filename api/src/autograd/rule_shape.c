/**
 * @file
 * @brief Règles de rétropropagation des changements de forme : transpose, unsqueeze, squeeze, expand.
 */
#include "main.h"

/** @brief Valeur du parent 0 du nœud. */
#define INPUT(node) ((node)->parents[0]->value)

/**
 * @brief Règle de transpose : on échange les mêmes axes.
 * @param node Nœud transpose : axes[0] et axes[1] sont les axes échangés.
 * @param out Reçoit la contribution.
 * @return true en cas de succès, false sinon (set_error).
 */
static bool transpose_rule(const autograd_node_t *node, tensor_t **out)
{
    *out = tensor_transpose(node->grad, node->axes[0], node->axes[1]);
    return *out != NULL;
}

/**
 * @brief Règle de unsqueeze et squeeze : le gradient reprend la forme de l'entrée.
 * @param node Nœud unsqueeze ou squeeze.
 * @param out Reçoit la contribution.
 * @return true en cas de succès, false sinon (set_error).
 */
static bool reshape_rule(const autograd_node_t *node, tensor_t **out)
{
    *out = autograd_reshape_like(node->grad, INPUT(node));
    return *out != NULL;
}

/**
 * @brief Règle de expand : on somme sur les axes diffusés.
 * @param node Nœud expand.
 * @param out Reçoit la contribution.
 * @return true en cas de succès, false sinon (set_error).
 */
static bool expand_rule(const autograd_node_t *node, tensor_t **out)
{
    *out = autograd_unbroadcast(node->grad, tensor_ndim(INPUT(node)), tensor_shape(INPUT(node)));
    return *out != NULL;
}

/**
 * @brief Règle de rétropropagation de transpose, unsqueeze, squeeze et expand.
 * @param node Nœud de l'une de ces opérations (un seul parent).
 * @param parent Parent dont on veut la contribution (0).
 * @param out Reçoit la contribution, de la forme du parent.
 * @return true en cas de succès, false sinon (set_error).
 */
bool autograd_rule_shape(const autograd_node_t *node, size_t parent, tensor_t **out)
{
    (void)parent;
    switch (node->op){
    case AG_TRANSPOSE: return transpose_rule(node, out);
    case AG_EXPAND: return expand_rule(node, out);
    default: return reshape_rule(node, out);
    }
}
