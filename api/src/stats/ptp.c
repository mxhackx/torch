/**
 * @file
 * @brief Étendue max − min et comptage des valeurs non nulles.
 */
#include "main.h"

/**
 * @brief Étendue max − min le long d'un axe.
 *
 * @param tensor Tenseur source, non vide.
 * @param axis Axe réduit, négatif depuis la fin.
 * @param keepdim true pour garder l'axe avec une taille de 1.
 * @return Un nouveau tenseur, ou NULL en cas d'échec.
 */
tensor_t *stats_ptp(const tensor_t *tensor, int axis, bool keepdim)
{
    tensor_t *min;
    tensor_t *max;
    tensor_t *ptp;

    if (!tensor_usable("stats_ptp", tensor))
        return NULL;
    min = tensor_min(tensor, axis, keepdim);
    max = min ? tensor_max(tensor, axis, keepdim) : NULL;
    ptp = max ? tensor_sub(max, min) : NULL;
    tensor_release(max);
    tensor_release(min);
    return ptp;
}

/**
 * @brief Nombre d'éléments différents de zéro le long d'un axe.
 *
 * @param tensor Tenseur source.
 * @param axis Axe réduit, négatif depuis la fin.
 * @param keepdim true pour garder l'axe avec une taille de 1.
 * @return Un nouveau tenseur int64, ou NULL en cas d'échec.
 */
tensor_t *stats_count_nonzero(const tensor_t *tensor, int axis, bool keepdim)
{
    return tensor_reduce("stats_count_nonzero", tensor, axis, keepdim, REDUCE_NE, 0.0);
}
