/**
 * @file
 * @brief Autres opérations unaires du graphe : squeeze, contiguous.
 */
#include "main.h"

/**
 * @brief Retire les axes de taille 1.
 * @param a Opérande, NULL refusé.
 * @return Le nœud résultat, ou NULL (set_error).
 */
autograd_node_t *autograd_squeeze(autograd_node_t *a)
{
    return autograd_unary_op("autograd_squeeze", AG_SQUEEZE, tensor_squeeze, a);
}

/**
 * @brief Copie contiguë en mémoire (une vue si a l'est déjà).
 * @param a Opérande, NULL refusé.
 * @return Le nœud résultat, ou NULL (set_error).
 */
autograd_node_t *autograd_contiguous(autograd_node_t *a)
{
    return autograd_unary_op("autograd_contiguous", AG_CONTIGUOUS, tensor_contiguous, a);
}
