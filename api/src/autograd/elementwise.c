/**
 * @file
 * @brief Fonctions élément par élément du graphe : neg, abs, log, exp, sqrt.
 */
#include "main.h"

/**
 * @brief Opposé -a.
 * @param a Opérande, NULL refusé.
 * @return Le nœud résultat, ou NULL (set_error).
 */
autograd_node_t *autograd_neg(autograd_node_t *a)
{
    return autograd_unary_op("autograd_neg", AG_NEG, tensor_neg, a);
}

/**
 * @brief Valeur absolue de a.
 * @param a Opérande, NULL refusé.
 * @return Le nœud résultat, ou NULL (set_error).
 */
autograd_node_t *autograd_abs(autograd_node_t *a)
{
    return autograd_unary_op("autograd_abs", AG_ABS, tensor_abs, a);
}

/**
 * @brief Logarithme népérien.
 * @param a Opérande, NULL refusé.
 * @return Le nœud résultat, ou NULL (set_error).
 */
autograd_node_t *autograd_log(autograd_node_t *a)
{
    return autograd_unary_op("autograd_log", AG_LOG, tensor_log, a);
}

/**
 * @brief Exponentielle.
 * @param a Opérande, NULL refusé.
 * @return Le nœud résultat, ou NULL (set_error).
 */
autograd_node_t *autograd_exp(autograd_node_t *a)
{
    return autograd_unary_op("autograd_exp", AG_EXP, tensor_exp, a);
}

/**
 * @brief Racine carrée.
 * @param a Opérande, NULL refusé.
 * @return Le nœud résultat, ou NULL (set_error).
 */
autograd_node_t *autograd_sqrt(autograd_node_t *a)
{
    return autograd_unary_op("autograd_sqrt", AG_SQRT, tensor_sqrt, a);
}
