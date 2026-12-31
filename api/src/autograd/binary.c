/**
 * @file
 * @brief Autres opérations binaires du graphe : pow, matmul, dot.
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
