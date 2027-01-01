/**
 * @file
 * @brief Règles de rétropropagation de contiguous et cast.
 */
#include "main.h"

/**
 * @brief Règle de rétropropagation de contiguous et cast.
 * @param node Nœud contiguous ou cast (un seul parent).
 * @param parent Parent dont on veut la contribution (0).
 * @param out Reçoit la contribution, de la forme et du dtype du parent.
 * @return true en cas de succès, false sinon (set_error).
 * @note contiguous ne change pas les valeurs : le gradient passe tel quel.
 * cast ramène le gradient au dtype de l'entrée.
 */
bool autograd_rule_copy(const autograd_node_t *node, size_t parent, tensor_t **out)
{
    (void)parent;
    if (node->op == AG_CAST)
        *out = tensor_cast(node->grad, tensor_dtype(node->parents[0]->value));
    else
        *out = tensor_contiguous(node->grad);
    return *out != NULL;
}
