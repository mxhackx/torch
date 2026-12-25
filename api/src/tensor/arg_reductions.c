/**
 * @file
 * @brief Position des extremums le long d'un axe.
 */
#include "main.h"

/**
 * @brief Position de la plus grande valeur.
 *
 * @param tensor Tenseur source.
 * @param axis Axe réduit, négatif depuis la fin.
 * @param keepdim true pour garder l'axe avec une taille de 1.
 * @return Un nouveau tenseur, ou NULL en cas d'échec.
 * @note Résultat int64 ; première position en cas d'égalité ; un NaN l'emporte.
 */
tensor_t *tensor_argmax(const tensor_t *tensor, int axis, bool keepdim)
{
    return tensor_reduce("tensor_argmax", tensor, axis, keepdim, REDUCE_ARGMAX, 0.0);
}

/**
 * @brief Position de la plus petite valeur.
 *
 * @param tensor Tenseur source.
 * @param axis Axe réduit, négatif depuis la fin.
 * @param keepdim true pour garder l'axe avec une taille de 1.
 * @return Un nouveau tenseur, ou NULL en cas d'échec.
 * @note Résultat int64 ; première position en cas d'égalité ; un NaN l'emporte.
 */
tensor_t *tensor_argmin(const tensor_t *tensor, int axis, bool keepdim)
{
    return tensor_reduce("tensor_argmin", tensor, axis, keepdim, REDUCE_ARGMIN, 0.0);
}
