/**
 * @file
 * @brief Réductions du graphe : sum, mean, max, min.
 */
#include "main.h"

/**
 * @brief Somme sur un axe.
 * @param a Opérande, NULL refusé.
 * @param axis Axe réduit, négatif depuis la fin.
 * @param keepdim true pour garder l'axe avec une taille de 1.
 * @return Le nœud résultat, ou NULL (set_error).
 */
autograd_node_t *autograd_sum(autograd_node_t *a, int axis, bool keepdim)
{
    return autograd_reduce_op("autograd_sum", AG_SUM, tensor_sum, a, axis, keepdim);
}

/**
 * @brief Moyenne sur un axe (flottants).
 * @param a Opérande, NULL refusé.
 * @param axis Axe réduit, négatif depuis la fin.
 * @param keepdim true pour garder l'axe avec une taille de 1.
 * @return Le nœud résultat, ou NULL (set_error).
 */
autograd_node_t *autograd_mean(autograd_node_t *a, int axis, bool keepdim)
{
    return autograd_reduce_op("autograd_mean", AG_MEAN, tensor_mean, a, axis, keepdim);
}

/**
 * @brief Maximum sur un axe.
 * @param a Opérande, NULL refusé.
 * @param axis Axe réduit, négatif depuis la fin.
 * @param keepdim true pour garder l'axe avec une taille de 1.
 * @return Le nœud résultat, ou NULL (set_error).
 */
autograd_node_t *autograd_max(autograd_node_t *a, int axis, bool keepdim)
{
    return autograd_reduce_op("autograd_max", AG_MAX, tensor_max, a, axis, keepdim);
}

/**
 * @brief Minimum sur un axe.
 * @param a Opérande, NULL refusé.
 * @param axis Axe réduit, négatif depuis la fin.
 * @param keepdim true pour garder l'axe avec une taille de 1.
 * @return Le nœud résultat, ou NULL (set_error).
 */
autograd_node_t *autograd_min(autograd_node_t *a, int axis, bool keepdim)
{
    return autograd_reduce_op("autograd_min", AG_MIN, tensor_min, a, axis, keepdim);
}
