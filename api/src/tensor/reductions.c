/**
 * @file
 * @brief Somme, moyenne et extremums le long d'un axe.
 */
#include "main.h"

/**
 * @brief Somme des valeurs le long d'un axe.
 *
 * @param tensor Tenseur source.
 * @param axis Axe réduit, négatif depuis la fin.
 * @param keepdim true pour garder l'axe avec une taille de 1.
 * @return Un nouveau tenseur, ou NULL en cas d'échec.
 * @note Entiers et bool donnent un int64 ; un flottant garde son dtype.
 */
tensor_t *tensor_sum(const tensor_t *tensor, int axis, bool keepdim)
{
    return tensor_reduce("tensor_sum", tensor, axis, keepdim, REDUCE_SUM, 0.0);
}

/**
 * @brief Moyenne des valeurs le long d'un axe.
 *
 * @param tensor Tenseur source.
 * @param axis Axe réduit, négatif depuis la fin.
 * @param keepdim true pour garder l'axe avec une taille de 1.
 * @return Un nouveau tenseur, ou NULL en cas d'échec.
 * @note Réservée aux flottants. Un axe vide donne NaN.
 */
tensor_t *tensor_mean(const tensor_t *tensor, int axis, bool keepdim)
{
    return tensor_reduce("tensor_mean", tensor, axis, keepdim, REDUCE_MEAN, 0.0);
}

/**
 * @brief Plus grande valeur le long d'un axe.
 *
 * @param tensor Tenseur source.
 * @param axis Axe réduit, négatif depuis la fin.
 * @param keepdim true pour garder l'axe avec une taille de 1.
 * @return Un nouveau tenseur, ou NULL en cas d'échec.
 * @note Un NaN l'emporte. Un axe vide est une erreur.
 */
tensor_t *tensor_max(const tensor_t *tensor, int axis, bool keepdim)
{
    return tensor_reduce("tensor_max", tensor, axis, keepdim, REDUCE_MAX, 0.0);
}

/**
 * @brief Plus petite valeur le long d'un axe.
 *
 * @param tensor Tenseur source.
 * @param axis Axe réduit, négatif depuis la fin.
 * @param keepdim true pour garder l'axe avec une taille de 1.
 * @return Un nouveau tenseur, ou NULL en cas d'échec.
 * @note Un NaN l'emporte. Un axe vide est une erreur.
 */
tensor_t *tensor_min(const tensor_t *tensor, int axis, bool keepdim)
{
    return tensor_reduce("tensor_min", tensor, axis, keepdim, REDUCE_MIN, 0.0);
}
