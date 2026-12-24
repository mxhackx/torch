/**
 * @file
 * @brief Écart interquartile, bornes de Tukey et mise à l'échelle robuste.
 */
#include "main.h"

/**
 * @brief Écart interquartile Q3 − Q1 le long d'un axe.
 *
 * @param tensor Tenseur source, non vide.
 * @param axis Axe réduit, négatif depuis la fin.
 * @param keepdim true pour garder l'axe avec une taille de 1.
 * @param method Méthode d'interpolation des deux quartiles.
 * @return Un nouveau tenseur, ou NULL en cas d'échec.
 */
tensor_t *stats_iqr(const tensor_t *tensor, int axis, bool keepdim, interp_t method)
{
    tensor_t *lower = stats_percentile("stats_iqr", tensor, 25.0, axis, keepdim, method);
    tensor_t *upper = lower ? stats_percentile("stats_iqr", tensor, 75.0, axis, keepdim, method) : NULL;
    tensor_t *iqr = upper ? tensor_sub(upper, lower) : NULL;

    tensor_release(lower);
    tensor_release(upper);
    return iqr;
}

/**
 * @brief Bornes de Tukey Q1 − k·IQR et Q3 + k·IQR le long d'un axe.
 *
 * @param tensor Tenseur source, non vide.
 * @param tukey_factor Facteur k, positif ou nul (1,5 d'usage).
 * @param axis Axe réduit, négatif depuis la fin.
 * @param lower Reçoit la borne basse, de taille 1 sur l'axe (NULL en cas d'échec).
 * @param upper Reçoit la borne haute, de taille 1 sur l'axe (NULL en cas d'échec).
 * @return true en cas de succès. Les deux tenseurs sont alors à libérer.
 * @note Les valeurs de lower et upper à l'appel sont écrasées, sans être libérées.
 */
bool stats_outlier_bounds(const tensor_t *tensor, double tukey_factor, int axis, tensor_t **lower, tensor_t **upper)
{
    tensor_t *q1;
    tensor_t *q3;
    tensor_t *iqr;
    tensor_t *margin;
    tensor_t *low;
    tensor_t *high;

    if (!lower || !upper){
        set_error("stats_outlier_bounds: output pointer is NULL");
        return false;
    }
    *lower = NULL;
    *upper = NULL;
    if (tukey_factor != tukey_factor || tukey_factor < 0.0){
        set_error("stats_outlier_bounds: invalid tukey_factor got %f must be >= 0", tukey_factor);
        return false;
    }
    q1 = stats_percentile("stats_outlier_bounds", tensor, 25.0, axis, true, INTERP_LINEAR);
    q3 = q1 ? stats_percentile("stats_outlier_bounds", tensor, 75.0, axis, true, INTERP_LINEAR) : NULL;
    iqr = q3 ? tensor_sub(q3, q1) : NULL;
    margin = iqr ? tensor_mul_scalar(iqr, &tukey_factor, DT_FLOAT64) : NULL;
    low = margin ? tensor_sub(q1, margin) : NULL;
    high = low ? tensor_add(q3, margin) : NULL;
    tensor_release(q1);
    tensor_release(q3);
    tensor_release(iqr);
    tensor_release(margin);
    if (!high){
        tensor_release(low);
        return false;
    }
    *lower = low;
    *upper = high;
    return true;
}

/**
 * @brief Centre sur la médiane et réduit par l'IQR : (x − médiane) / IQR.
 *
 * @param tensor Tenseur source, non vide.
 * @param axis Axe de la médiane et de l'IQR, négatif depuis la fin.
 * @return Un tenseur de la forme de la source, ou NULL en cas d'échec.
 * @note Un IQR nul donne inf ou NaN : aucune valeur de remplacement.
 */
tensor_t *stats_robust_scale(const tensor_t *tensor, int axis)
{
    tensor_t *median = stats_percentile("stats_robust_scale", tensor, 50.0, axis, true, INTERP_LINEAR);
    tensor_t *iqr = median ? stats_iqr(tensor, axis, true, INTERP_LINEAR) : NULL;
    tensor_t *centered = iqr ? tensor_sub_broadcast(tensor, median) : NULL;
    tensor_t *scaled = centered ? tensor_div_broadcast(centered, iqr) : NULL;

    tensor_release(median);
    tensor_release(iqr);
    tensor_release(centered);
    return scaled;
}
