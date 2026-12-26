/**
 * @file
 * @brief Moment d'ordre quelconque, asymétrie et aplatissement.
 */
#include "main.h"

/**
 * @brief Moment d'ordre order, avec le nom de l'appelant dans les erreurs.
 *
 * @param caller Nom de la fonction publique, pour les messages d'erreur.
 * @param tensor Tenseur source non vide.
 * @param weights Poids diffusables vers la shape ; NULL pour des poids égaux.
 * @param order Ordre, positif ou nul.
 * @param center Centre c : moyenne (pondérée si weights), médiane, mode ou valeur.
 * @param value Valeur du centre, lue seulement pour CENTER_CUSTOM_VALUE.
 * @param axis Axe réduit, négatif depuis la fin.
 * @param keepdim true pour garder l'axe avec une taille de 1.
 * @return Un nouveau tenseur flottant, ou NULL en cas d'échec.
 */
tensor_t *stats_moment_as(const char *caller, const tensor_t *tensor, const tensor_t *weights, int64_t order, center_t center, double value, int axis, bool keepdim)
{
    double exponent = (double)order;
    tensor_t *src = NULL;
    tensor_t *mean = NULL;
    tensor_t *dev = NULL;
    tensor_t *power = NULL;
    tensor_t *out = NULL;

    if (!stats_check_axis(caller, tensor, &axis))
        return NULL;
    if (order < 0){
        set_error("%s: invalid order got %" PRId64 " must be >= 0", caller, order);
        return NULL;
    }
    if (!dtype_is_float(tensor->dtype) && !(src = tensor_cast(tensor, DT_FLOAT64)))
        return NULL;
    if (weights && center == CENTER_MEAN){
        mean = stats_weighted_mean(caller, src ? src : tensor, weights, axis, true);
        dev = mean ? tensor_sub_broadcast(src ? src : tensor, mean) : NULL;
    } else
        dev = stats_sub_center(caller, src ? src : tensor, center, value, &axis);
    power = dev ? tensor_pow_scalar(dev, &exponent, DT_FLOAT64) : NULL;
    out = power ? stats_weighted_mean(caller, power, weights, axis, keepdim) : NULL;
    tensor_release(src);
    tensor_release(mean);
    tensor_release(dev);
    tensor_release(power);
    return out;
}

/**
 * @brief Moment d'ordre order autour de c : Σ w_i (x_i − c)^order / Σ w_i.
 *
 * @param tensor Tenseur source non vide.
 * @param weights Poids diffusables vers la shape ; NULL pour des poids égaux.
 * @param order Ordre, positif ou nul.
 * @param center Centre c : moyenne (pondérée si weights), médiane, mode ou valeur.
 * @param value Valeur du centre, lue seulement pour CENTER_CUSTOM_VALUE.
 * @param axis Axe réduit, négatif depuis la fin.
 * @param keepdim true pour garder l'axe avec une taille de 1.
 * @return Un nouveau tenseur flottant, ou NULL en cas d'échec.
 * @note Un tenseur entier est converti en float64.
 */
tensor_t *stats_moment(const tensor_t *tensor, const tensor_t *weights, int64_t order, center_t center, double value, int axis, bool keepdim)
{
    return stats_moment_as("stats_moment", tensor, weights, order, center, value, axis, keepdim);
}

/**
 * @brief Calcule m_2 et m_order autour de la moyenne, sans poids.
 *
 * @param caller Nom de la fonction publique, pour les messages d'erreur.
 * @param tensor Tenseur source non vide.
 * @param order Ordre du second moment demandé (3 ou 4).
 * @param axis Axe réduit, négatif depuis la fin.
 * @param keepdim true pour garder l'axe avec une taille de 1.
 * @param m2 Reçoit m_2 (à libérer).
 * @param mk Reçoit m_order (à libérer).
 * @return true en cas de succès, false sinon (rien à libérer).
 */
static bool moments(const char *caller, const tensor_t *tensor, int64_t order, int axis, bool keepdim, tensor_t **m2, tensor_t **mk)
{
    *m2 = stats_moment_as(caller, tensor, NULL, 2, CENTER_MEAN, 0.0, axis, keepdim);
    *mk = *m2 ? stats_moment_as(caller, tensor, NULL, order, CENTER_MEAN, 0.0, axis, keepdim) : NULL;
    if (*mk)
        return true;
    tensor_release(*m2);
    *m2 = NULL;
    return false;
}

/**
 * @brief Asymétrie m_3 / m_2^1,5, avec m_k = Σ (x_i − x̄)^k / n.
 *
 * @param tensor Tenseur source non vide.
 * @param axis Axe réduit, négatif depuis la fin.
 * @param keepdim true pour garder l'axe avec une taille de 1.
 * @return Un nouveau tenseur flottant, ou NULL en cas d'échec.
 * @note Une ligne constante (m_2 = 0) donne NaN.
 */
tensor_t *stats_skew(const tensor_t *tensor, int axis, bool keepdim)
{
    double power = 1.5;
    tensor_t *m2;
    tensor_t *m3;
    tensor_t *den;
    tensor_t *out = NULL;

    if (!moments("stats_skew", tensor, 3, axis, keepdim, &m2, &m3))
        return NULL;
    den = tensor_pow_scalar(m2, &power, DT_FLOAT64);
    out = den ? tensor_div(m3, den) : NULL;
    tensor_release(m2);
    tensor_release(m3);
    tensor_release(den);
    return out;
}

/**
 * @brief Aplatissement en excès m_4 / m_2² − 3.
 *
 * @param tensor Tenseur source non vide.
 * @param axis Axe réduit, négatif depuis la fin.
 * @param keepdim true pour garder l'axe avec une taille de 1.
 * @return Un nouveau tenseur flottant, ou NULL en cas d'échec.
 * @note Une ligne constante (m_2 = 0) donne NaN.
 */
tensor_t *stats_kurtosis(const tensor_t *tensor, int axis, bool keepdim)
{
    double three = 3.0;
    tensor_t *m2;
    tensor_t *m4;
    tensor_t *den;
    tensor_t *ratio = NULL;
    tensor_t *out = NULL;

    if (!moments("stats_kurtosis", tensor, 4, axis, keepdim, &m2, &m4))
        return NULL;
    den = tensor_mul(m2, m2);
    ratio = den ? tensor_div(m4, den) : NULL;
    out = ratio ? tensor_sub_scalar(ratio, &three, DT_FLOAT64) : NULL;
    tensor_release(m2);
    tensor_release(m4);
    tensor_release(den);
    tensor_release(ratio);
    return out;
}
