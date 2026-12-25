/**
 * @file
 * @brief Normalisations : z-score, échelle autour de la moyenne et min-max.
 */
#include "main.h"

/**
 * @brief Centre et réduit : (x_i − x̄) / σ le long d'un axe.
 *
 * @param tensor Tenseur source flottant, non vide.
 * @param ddof Degrés de liberté de l'écart-type (0 population, 1 échantillon).
 * @param axis Axe, négatif depuis la fin.
 * @return Un tenseur de la forme de la source, ou NULL en cas d'échec.
 * @note Un écart-type nul donne NaN ou inf.
 */
tensor_t *stats_zscore(const tensor_t *tensor, int64_t ddof, int axis)
{
    tensor_t *mean;
    tensor_t *std;
    tensor_t *sub;
    tensor_t *out;

    if (!tensor_usable("stats_zscore", tensor))
        return NULL;
    mean = tensor_mean(tensor, axis, true);
    std = mean ? stats_std(tensor, ddof, axis, true) : NULL;
    sub = std ? tensor_sub_broadcast(tensor, mean) : NULL;
    out = sub ? tensor_div_broadcast(sub, std) : NULL;
    tensor_release(mean);
    tensor_release(std);
    tensor_release(sub);
    return out;
}

/**
 * @brief Z-score d'une valeur par rapport à la distribution du tenseur : (x − x̄) / σ.
 *
 * @param tensor Tenseur de référence flottant, non vide.
 * @param ddof Degrés de liberté de l'écart-type (0 population, 1 échantillon).
 * @param axis Axe de la distribution, négatif depuis la fin.
 * @param value Valeur(s) à normaliser, diffusée(s) contre la moyenne (axe gardé à 1).
 * @return Un tenseur de la forme diffusée de value et de la moyenne, ou NULL en cas d'échec.
 * @note Un écart-type nul donne NaN ou inf.
 */
tensor_t *stats_zscore_value(const tensor_t *tensor, int64_t ddof, int axis, const tensor_t *value)
{
    tensor_t *mean;
    tensor_t *std;
    tensor_t *sub;
    tensor_t *out;

    if (!tensor_usable("stats_zscore_value", tensor) || !tensor_usable("stats_zscore_value", value))
        return NULL;
    mean = tensor_mean(tensor, axis, true);
    std = mean ? stats_std(tensor, ddof, axis, true) : NULL;
    sub = std ? tensor_sub_broadcast(value, mean) : NULL;
    out = sub ? tensor_div_broadcast(sub, std) : NULL;
    tensor_release(mean);
    tensor_release(std);
    tensor_release(sub);
    return out;
}

/**
 * @brief Centre sur la moyenne et divise par l'étendue : (x_i − x̄) / (max − min).
 *
 * @param tensor Tenseur source flottant, non vide.
 * @param axis Axe, négatif depuis la fin.
 * @return Un tenseur de la forme de la source, ou NULL en cas d'échec.
 * @note Une étendue nulle donne NaN ou inf.
 */
tensor_t *stats_mean_scale(const tensor_t *tensor, int axis)
{
    tensor_t *mean;
    tensor_t *ptp;
    tensor_t *sub;
    tensor_t *out;

    if (!tensor_usable("stats_mean_scale", tensor))
        return NULL;
    mean = tensor_mean(tensor, axis, true);
    ptp = mean ? stats_ptp(tensor, axis, true) : NULL;
    sub = ptp ? tensor_sub_broadcast(tensor, mean) : NULL;
    out = sub ? tensor_div_broadcast(sub, ptp) : NULL;
    tensor_release(mean);
    tensor_release(ptp);
    tensor_release(sub);
    return out;
}

/**
 * @brief Ramène chaque ligne dans [0, 1] : (x_i − min) / (max − min).
 *
 * @param tensor Tenseur source, non vide.
 * @param axis Axe, négatif depuis la fin.
 * @return Un tenseur de la forme de la source, ou NULL en cas d'échec.
 * @note Une étendue nulle donne NaN ou inf.
 */
tensor_t *stats_minmax_scale(const tensor_t *tensor, int axis)
{
    tensor_t *min;
    tensor_t *ptp;
    tensor_t *sub;
    tensor_t *out;

    if (!tensor_usable("stats_minmax_scale", tensor))
        return NULL;
    min = tensor_min(tensor, axis, true);
    ptp = min ? stats_ptp(tensor, axis, true) : NULL;
    sub = ptp ? tensor_sub_broadcast(tensor, min) : NULL;
    out = sub ? tensor_div_broadcast(sub, ptp) : NULL;
    tensor_release(min);
    tensor_release(ptp);
    tensor_release(sub);
    return out;
}
