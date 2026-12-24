/**
 * @file
 * @brief Écarts absolus moyen et médian autour d'un centre.
 */
#include "main.h"

/**
 * @brief Écart absolu moyen Σ abs(x_i − c) / n le long d'un axe.
 *
 * @param tensor Tenseur source, non vide.
 * @param center Centre : moyenne, médiane, mode ou valeur donnée.
 * @param value Valeur du centre, lue seulement pour CENTER_CUSTOM_VALUE.
 * @param axis Axe réduit, négatif depuis la fin.
 * @param keepdim true pour garder l'axe avec une taille de 1.
 * @return Un nouveau tenseur flottant, ou NULL en cas d'échec.
 * @note CENTER_MEAN demande un tenseur flottant (stats_mean).
 */
tensor_t *stats_mean_absolute_deviation(const tensor_t *tensor, center_t center, double value, int axis, bool keepdim)
{
    tensor_t *deviation = stats_sub_center("stats_mean_absolute_deviation", tensor, center, value, &axis);
    tensor_t *absolute = deviation ? tensor_abs(deviation) : NULL;
    tensor_t *sum = absolute ? tensor_sum(absolute, axis, keepdim) : NULL;
    tensor_t *mad = NULL;
    double n;

    if (sum){
        n = (double)tensor->shape[axis];
        mad = tensor_div_scalar(sum, &n, DT_FLOAT64);
    }
    tensor_release(deviation);
    tensor_release(absolute);
    tensor_release(sum);
    return mad;
}

/**
 * @brief Écart absolu médian médiane(abs(x_i − c)) le long d'un axe.
 *
 * @param tensor Tenseur source, non vide.
 * @param center Centre : moyenne, médiane, mode ou valeur donnée.
 * @param value Valeur du centre, lue seulement pour CENTER_CUSTOM_VALUE.
 * @param axis Axe réduit, négatif depuis la fin.
 * @param keepdim true pour garder l'axe avec une taille de 1.
 * @return Un nouveau tenseur, ou NULL en cas d'échec.
 * @note Sans facteur d'échelle (SciPy multiplie par 1,4826 pour un écart-type).
 */
tensor_t *stats_median_absolute_deviation(const tensor_t *tensor, center_t center, double value, int axis, bool keepdim)
{
    tensor_t *deviation = stats_sub_center("stats_median_absolute_deviation", tensor, center, value, &axis);
    tensor_t *absolute = deviation ? tensor_abs(deviation) : NULL;
    tensor_t *mad = absolute ? stats_percentile("stats_median_absolute_deviation", absolute, 50.0, axis, keepdim, INTERP_LINEAR) : NULL;

    tensor_release(deviation);
    tensor_release(absolute);
    return mad;
}
