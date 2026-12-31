/**
 * @file
 * @brief Autres opérations unaires du graphe : square, sign, squeeze, contiguous.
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

/**
 * @brief Carré a * a.
 * @param a Opérande, NULL refusé.
 * @return Le nœud résultat, ou NULL (set_error).
 */
autograd_node_t *autograd_square(autograd_node_t *a)
{
    return autograd_unary_op("autograd_square", AG_SQUARE, tensor_square, a);
}

/**
 * @brief Signe de a (-1, 0 ou 1), de gradient nul.
 * @param a Opérande, NULL refusé.
 * @return Le nœud résultat, ou NULL (set_error).
 */
autograd_node_t *autograd_sign(autograd_node_t *a)
{
    return autograd_unary_op("autograd_sign", AG_SIGN, tensor_sign, a);
}
