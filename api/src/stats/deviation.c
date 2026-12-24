/**
 * @file
 * @brief Écarts absolus moyen et médian autour d'un centre.
 */
#include "main.h"

/**
 * @brief Calcule x − c, où c est le centre choisi, diffusé sur l'axe.
 *
 * @param caller Nom de la fonction publique, pour les messages d'erreur.
 * @param tensor Tenseur source, non vide.
 * @param center Centre : moyenne, médiane, mode ou valeur donnée.
 * @param value Valeur du centre, lue seulement pour CENTER_CUSTOM_VALUE.
 * @param axis Axe, négatif depuis la fin ; reçoit l'axe positif.
 * @return Un tenseur de la forme de la source, ou NULL en cas d'échec.
 */
static tensor_t *sub_center(const char *caller, const tensor_t *tensor, center_t center, double value, int *axis)
{
    tensor_t *t_center = NULL;
    tensor_t *out;

    if (!tensor_usable(caller, tensor))
        return NULL;
    if (tensor_is_empty(tensor)){
        set_error("%s: tensor is empty", caller);
        return NULL;
    }
    if (*axis >= tensor->ndim || *axis < -tensor->ndim){
        set_error("%s: invalid axis got %d must be between [%d, %d[", caller, *axis, -tensor->ndim, tensor->ndim);
        return NULL;
    }
    if (*axis < 0)
        *axis += tensor->ndim;
    if ((unsigned)center >= CENTER_COUNT){
        set_error("%s: invalid center", caller);
        return NULL;
    }
    if (center == CENTER_CUSTOM_VALUE)
        return tensor_sub_scalar(tensor, &value, DT_FLOAT64);
    if (center == CENTER_MEAN)
        t_center = stats_mean(tensor, *axis, true);
    else if (center == CENTER_MEDIAN)
        t_center = stats_median(tensor, *axis, true);
    else
        t_center = stats_mode(tensor, *axis, true);
    out = t_center ? tensor_sub_broadcast(tensor, t_center) : NULL;
    tensor_release(t_center);
    return out;
}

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
    tensor_t *deviation = sub_center("stats_mean_absolute_deviation", tensor, center, value, &axis);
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
    tensor_t *deviation = sub_center("stats_median_absolute_deviation", tensor, center, value, &axis);
    tensor_t *absolute = deviation ? tensor_abs(deviation) : NULL;
    tensor_t *mad = absolute ? stats_percentile("stats_median_absolute_deviation", absolute, 50.0, axis, keepdim, INTERP_LINEAR) : NULL;

    tensor_release(deviation);
    tensor_release(absolute);
    return mad;
}
