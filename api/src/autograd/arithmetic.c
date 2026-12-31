/**
 * @file
 * @brief Opérations arithmétiques du graphe : add, sub, mul, div, mod.
 */
#include "main.h"

/**
 * @brief Somme a + b.
 * @param a Premier opérande, NULL refusé.
 * @param b Second opérande, NULL refusé.
 * @return Le nœud résultat, ou NULL (set_error).
 * @note Les formes se diffusent (tensor_add_broadcast).
 */
autograd_node_t *autograd_add(autograd_node_t *a, autograd_node_t *b)
{
    return autograd_binary_op("autograd_add", AG_ADD, tensor_add_broadcast, a, b);
}

/**
 * @brief Différence a - b.
 * @param a Premier opérande, NULL refusé.
 * @param b Second opérande, NULL refusé.
 * @return Le nœud résultat, ou NULL (set_error).
 * @note Les formes se diffusent (tensor_sub_broadcast).
 */
autograd_node_t *autograd_sub(autograd_node_t *a, autograd_node_t *b)
{
    return autograd_binary_op("autograd_sub", AG_SUB, tensor_sub_broadcast, a, b);
}

/**
 * @brief Produit élément par élément a * b.
 * @param a Premier opérande, NULL refusé.
 * @param b Second opérande, NULL refusé.
 * @return Le nœud résultat, ou NULL (set_error).
 * @note Les formes se diffusent (tensor_mul_broadcast).
 */
autograd_node_t *autograd_mul(autograd_node_t *a, autograd_node_t *b)
{
    return autograd_binary_op("autograd_mul", AG_MUL, tensor_mul_broadcast, a, b);
}

/**
 * @brief Quotient a / b.
 * @param a Premier opérande, NULL refusé.
 * @param b Second opérande, NULL refusé.
 * @return Le nœud résultat, ou NULL (set_error).
 * @note Les formes se diffusent (tensor_div_broadcast).
 */
autograd_node_t *autograd_div(autograd_node_t *a, autograd_node_t *b)
{
    return autograd_binary_op("autograd_div", AG_DIV, tensor_div_broadcast, a, b);
}

/**
 * @brief Reste a % b (fmod pour les flottants).
 * @param a Premier opérande, NULL refusé.
 * @param b Second opérande, NULL refusé.
 * @return Le nœud résultat, ou NULL (set_error).
 * @note Les formes se diffusent (tensor_mod_broadcast).
 */
autograd_node_t *autograd_mod(autograd_node_t *a, autograd_node_t *b)
{
    return autograd_binary_op("autograd_mod", AG_MOD, tensor_mod_broadcast, a, b);
}
