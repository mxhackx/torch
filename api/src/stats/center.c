/**
 * @file
 * @brief Soustraction d'un centre (moyenne, médiane, mode ou valeur) diffusé sur un axe.
 */
#include "main.h"

/**
 * @brief Calcule x − c, où c est le centre choisi, diffusé sur l'axe.
 *
 * Valide aussi le tenseur, l'axe et le centre pour les écarts (absolus ou
 * quadratiques).
 *
 * @param caller Nom de la fonction publique, pour les messages d'erreur.
 * @param tensor Tenseur source, non vide.
 * @param center Centre : moyenne, médiane, mode ou valeur donnée.
 * @param value Valeur du centre, lue seulement pour CENTER_CUSTOM_VALUE.
 * @param axis Axe, négatif depuis la fin ; reçoit l'axe positif.
 * @return Un tenseur de la forme de la source, ou NULL en cas d'échec.
 */
tensor_t *stats_sub_center(const char *caller, const tensor_t *tensor, center_t center, double value, int *axis)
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
