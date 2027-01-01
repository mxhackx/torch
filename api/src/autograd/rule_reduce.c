/**
 * @file
 * @brief Règles de rétropropagation des réductions : sum, mean, max, min.
 */
#include "main.h"

/** @brief Valeur du parent 0 du nœud. */
#define INPUT(node) ((node)->parents[0]->value)

/**
 * @brief Remet un résultat réduit à la forme de l'entrée par diffusion.
 * @param node Nœud réduit : axes[0] est l'axe, keepdim dit s'il est resté.
 * @param reduced Tenseur de la forme du résultat (le gradient amont, ou la valeur).
 * @return Un nouveau tenseur de la forme de l'entrée, ou NULL (set_error).
 */
static tensor_t *spread(const autograd_node_t *node, const tensor_t *reduced)
{
    tensor_t *kept = node->keepdim ? NULL : tensor_unsqueeze(reduced, node->axes[0]);
    tensor_t *out;

    if (!node->keepdim && !kept)
        return NULL;
    out = tensor_expand(kept ? kept : reduced, tensor_ndim(INPUT(node)), tensor_shape(INPUT(node)));
    tensor_release(kept);
    return out;
}

/**
 * @brief Règle de sum : le gradient amont est recopié sur l'axe réduit.
 * @param node Nœud sum.
 * @param out Reçoit la contribution.
 * @return true en cas de succès, false sinon (set_error).
 */
static bool sum_rule(const autograd_node_t *node, tensor_t **out)
{
    *out = spread(node, node->grad);
    return *out != NULL;
}

/**
 * @brief Règle de mean : comme sum, divisé par la taille de l'axe réduit.
 * @param node Nœud mean.
 * @param out Reçoit la contribution.
 * @return true en cas de succès, false sinon (set_error).
 */
static bool mean_rule(const autograd_node_t *node, tensor_t **out)
{
    tensor_t *spreaded = spread(node, node->grad);
    double size = (double)tensor_shape(INPUT(node))[node->axes[0]];

    *out = spreaded ? ag_scaled(spreaded, 1.0 / size) : NULL;
    tensor_release(spreaded);
    return *out != NULL;
}

/**
 * @brief Masque des éléments égaux à l'extremum, divisé par leur nombre.
 * @param node Nœud max ou min.
 * @return Un tenseur de la forme de l'entrée, dans le dtype du gradient, ou NULL.
 * @note Quand plusieurs éléments sont extrêmes, ils se partagent le gradient.
 */
static tensor_t *share(const autograd_node_t *node)
{
    tensor_t *best = spread(node, node->value);
    tensor_t *mask = best ? tensor_equal(INPUT(node), best) : NULL;
    tensor_t *count = NULL;
    tensor_t *shared = NULL;

    mask = ag_consume_cast(mask, tensor_dtype(node->grad));
    count = mask ? tensor_sum(mask, node->axes[0], true) : NULL;
    if (count){
        shared = tensor_div_broadcast(mask, count);
    }
    tensor_release(best);
    tensor_release(mask);
    tensor_release(count);
    return shared;
}

/**
 * @brief Règle de max et min : le gradient va aux éléments extrêmes.
 * @param node Nœud max ou min.
 * @param out Reçoit la contribution.
 * @return true en cas de succès, false sinon (set_error).
 */
static bool extremum_rule(const autograd_node_t *node, tensor_t **out)
{
    tensor_t *mask = share(node);
    tensor_t *up = mask ? spread(node, node->grad) : NULL;

    *out = up ? tensor_mul_broadcast(mask, up) : NULL;
    tensor_release(mask);
    tensor_release(up);
    return *out != NULL;
}

/**
 * @brief Règle de rétropropagation de sum, mean, max et min.
 * @param node Nœud de l'une de ces réductions (un seul parent).
 * @param parent Parent dont on veut la contribution (0).
 * @param out Reçoit la contribution, de la forme du parent.
 * @return true en cas de succès, false sinon (set_error).
 */
bool autograd_rule_reduce(const autograd_node_t *node, size_t parent, tensor_t **out)
{
    (void)parent;
    switch (node->op){
    case AG_SUM: return sum_rule(node, out);
    case AG_MEAN: return mean_rule(node, out);
    default: return extremum_rule(node, out);
    }
}
