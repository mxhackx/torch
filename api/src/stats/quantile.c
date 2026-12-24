/**
 * @file
 * @brief Quantile, quartile et médiane, appuyés sur stats_percentile.
 */
#include "main.h"

/**
 * @brief Quantile q d'un tenseur le long d'un axe.
 *
 * @param tensor Tenseur source, non vide.
 * @param q Quantile, de 0 à 1.
 * @param axis Axe réduit, négatif depuis la fin.
 * @param keepdim true pour garder l'axe avec une taille de 1.
 * @param method Méthode d'interpolation.
 * @return Un nouveau tenseur, ou NULL en cas d'échec.
 * @note Équivaut à stats_percentile(100 q).
 */
tensor_t *stats_quantile(const tensor_t *tensor, double q, int axis, bool keepdim, interp_t method)
{
    if (q != q || q < 0.0 || q > 1.0){
        set_error("stats_quantile: invalid q got %f must be between [0, 1]", q);
        return NULL;
    }
    return stats_percentile("stats_quantile", tensor, q * 100.0, axis, keepdim, method);
}

/**
 * @brief Quartile n d'un tenseur le long d'un axe.
 *
 * @param tensor Tenseur source, non vide.
 * @param n Numéro du quartile : 1, 2 (médiane) ou 3.
 * @param axis Axe réduit, négatif depuis la fin.
 * @param keepdim true pour garder l'axe avec une taille de 1.
 * @param method Méthode d'interpolation.
 * @return Un nouveau tenseur, ou NULL en cas d'échec.
 * @note Équivaut à stats_percentile(25 n).
 */
tensor_t *stats_quartile(const tensor_t *tensor, int n, int axis, bool keepdim, interp_t method)
{
    if (n < 1 || n > 3){
        set_error("stats_quartile: invalid n got %d must be 1, 2 or 3", n);
        return NULL;
    }
    return stats_percentile("stats_quartile", tensor, n * 25.0, axis, keepdim, method);
}

/**
 * @brief Médiane d'un tenseur le long d'un axe.
 *
 * @param tensor Tenseur source, non vide.
 * @param axis Axe réduit, négatif depuis la fin.
 * @param keepdim true pour garder l'axe avec une taille de 1.
 * @return Un nouveau tenseur, ou NULL en cas d'échec.
 * @note Équivaut à stats_percentile(50), méthode linéaire : la moyenne des deux
 * valeurs centrales quand la ligne est de taille paire.
 */
tensor_t *stats_median(const tensor_t *tensor, int axis, bool keepdim)
{
    return stats_percentile("stats_median", tensor, 50.0, axis, keepdim, INTERP_LINEAR);
}
