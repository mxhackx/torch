/**
 * @file
 * @brief Produit, moyenne et moyenne pondérée d'un tenseur, le long d'un axe.
 */
#include "main.h"

/**
 * @brief Produit des éléments le long d'un axe.
 *
 * @param tensor Tenseur source.
 * @param axis Axe réduit, négatif depuis la fin.
 * @param keepdim true pour garder l'axe avec une taille de 1.
 * @return Un nouveau tenseur, ou NULL en cas d'échec.
 * @note Un axe vide donne 1. Le produit d'entiers ou de bool donne un int64.
 */
tensor_t *stats_prod(const tensor_t *tensor, int axis, bool keepdim)
{
    return tensor_reduce("stats_prod", tensor, axis, keepdim, REDUCE_PROD, 0.0);
}

/**
 * @brief Moyenne des éléments le long d'un axe.
 *
 * @param tensor Tenseur de flottants.
 * @param axis Axe réduit, négatif depuis la fin.
 * @param keepdim true pour garder l'axe avec une taille de 1.
 * @return Un nouveau tenseur, ou NULL en cas d'échec.
 * @note Un tenseur entier est refusé : utiliser tensor_cast d'abord.
 */
tensor_t *stats_mean(const tensor_t *tensor, int axis, bool keepdim)
{
    return tensor_reduce("stats_mean", tensor, axis, keepdim, REDUCE_MEAN, 0.0);
}

/**
 * @brief Moyenne pondérée le long d'un axe : somme(t * w) / somme(w).
 *
 * @param tensor Tenseur source.
 * @param weights Poids, de la même shape ou diffusables vers elle.
 * @param axis Axe réduit, négatif depuis la fin.
 * @param keepdim true pour garder l'axe avec une taille de 1.
 * @return Un nouveau tenseur flottant, ou NULL en cas d'échec.
 * @note Un poids par ligne d'une matrice (n, 3) doit avoir la shape (n, 1).
 * @note Un tenseur entier donne un résultat float64.
 * @note Une somme de poids nulle est une erreur.
 * @note Sans poids (NULL), c'est la moyenne simple.
 */
tensor_t *stats_average(const tensor_t *tensor, const tensor_t *weights,
    int axis, bool keepdim)
{
    return stats_weighted_mean("stats_average", tensor, weights, axis, keepdim);
}

/**
 * @brief Vrai si au moins un élément de la ligne est non nul.
 *
 * @param tensor Tenseur source.
 * @param axis Axe réduit, négatif depuis la fin.
 * @param keepdim true pour garder l'axe avec une taille de 1.
 * @return Un nouveau tenseur bool, ou NULL en cas d'échec.
 * @note Un axe vide donne faux. Un NaN compte comme non nul.
 */
tensor_t *stats_any(const tensor_t *tensor, int axis, bool keepdim)
{
    return tensor_reduce("stats_any", tensor, axis, keepdim, REDUCE_ANY, 0.0);
}

/**
 * @brief Vrai si tous les éléments de la ligne sont non nuls.
 *
 * @param tensor Tenseur source.
 * @param axis Axe réduit, négatif depuis la fin.
 * @param keepdim true pour garder l'axe avec une taille de 1.
 * @return Un nouveau tenseur bool, ou NULL en cas d'échec.
 * @note Un axe vide donne vrai. Un NaN compte comme non nul.
 */
tensor_t *stats_all(const tensor_t *tensor, int axis, bool keepdim)
{
    return tensor_reduce("stats_all", tensor, axis, keepdim, REDUCE_ALL, 0.0);
}
