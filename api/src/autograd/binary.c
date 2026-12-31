/**
 * @file
 * @brief Autres opérations binaires du graphe : pow, maximum, minimum, matmul, dot.
 */
#include "main.h"

/**
 * @brief Puissance a ^ b.
 * @param a Premier opérande, NULL refusé.
 * @param b Second opérande, NULL refusé.
 * @return Le nœud résultat, ou NULL (set_error).
 * @note Les formes se diffusent (tensor_pow_broadcast).
 */
autograd_node_t *autograd_pow(autograd_node_t *a, autograd_node_t *b)
{
    return autograd_binary_op("autograd_pow", AG_POW, tensor_pow_broadcast, a, b);
}

/**
 * @brief Produit matriciel a @ b.
 * @param a Premier opérande, NULL refusé.
 * @param b Second opérande, NULL refusé.
 * @return Le nœud résultat, ou NULL (set_error).
 * @note Les formes se diffusent (tensor_matmul_broadcast).
 */
autograd_node_t *autograd_matmul(autograd_node_t *a, autograd_node_t *b)
{
    return autograd_binary_op("autograd_matmul", AG_MATMUL, tensor_matmul, a, b);
}

/**
 * @brief Produit scalaire de deux vecteurs.
 * @param a Premier opérande, NULL refusé.
 * @param b Second opérande, NULL refusé.
 * @return Le nœud résultat, ou NULL (set_error).
 * @note Les formes se diffusent (tensor_dot_broadcast).
 */
autograd_node_t *autograd_dot(autograd_node_t *a, autograd_node_t *b)
{
    return autograd_binary_op("autograd_dot", AG_DOT, tensor_dot, a, b);
}

/**
 * @brief Maximum élément par élément de a et b.
 * @param a Premier opérande, NULL refusé.
 * @param b Second opérande, NULL refusé.
 * @return Le nœud résultat, ou NULL (set_error).
 * @note Les formes se diffusent (tensor_maximum_broadcast). Un NaN l'emporte.
 */
autograd_node_t *autograd_maximum(autograd_node_t *a, autograd_node_t *b)
{
    return autograd_binary_op("autograd_maximum", AG_MAXIMUM, tensor_maximum_broadcast, a, b);
}

/**
 * @brief Minimum élément par élément de a et b.
 * @param a Premier opérande, NULL refusé.
 * @param b Second opérande, NULL refusé.
 * @return Le nœud résultat, ou NULL (set_error).
 * @note Les formes se diffusent (tensor_minimum_broadcast). Un NaN l'emporte.
 */
autograd_node_t *autograd_minimum(autograd_node_t *a, autograd_node_t *b)
{
    return autograd_binary_op("autograd_minimum", AG_MINIMUM, tensor_minimum_broadcast, a, b);
}
