/**
 * @file
 * @brief Variance, écart-type et somme des carrés des écarts autour d'un centre.
 */
#include "main.h"

/**
 * @brief Σ (x_i − c)² / (n − ddof) le long d'un axe.
 *
 * @param caller Nom de la fonction publique pour les messages d'erreur, ou NULL.
 * @param tensor Tenseur source, non vide.
 * @param ddof Degrés de liberté retirés de n ; n − ddof doit être > 0.
 * @param center Centre : moyenne, médiane, mode ou valeur donnée.
 * @param value Valeur du centre, lue seulement pour CENTER_CUSTOM_VALUE.
 * @param axis Axe réduit, négatif depuis la fin.
 * @param keepdim true pour garder l'axe avec une taille de 1.
 * @return Un nouveau tenseur flottant, ou NULL en cas d'échec.
 * @note Le résultat est en float64 (le scalaire de l'élévation au carré l'est).
 */
tensor_t *stats_squared_deviation(const char *caller, const tensor_t *tensor, int64_t ddof, center_t center, double value, int axis, bool keepdim)
{
    tensor_t *sub;
    tensor_t *square;
    tensor_t *sum;
    tensor_t *var;
    const double two = 2.0;
    double len;

    if (!caller)
        caller = "stats_squared_deviation";
    sub = stats_sub_center(caller, tensor, center, value, &axis);
    if (!sub)
        return NULL;
    len = (double)tensor->shape[axis] - (double)ddof;
    if (len <= 0){
        set_error("%s: invalid ddof got %" PRId64 " must be < %" PRIu64, caller, ddof, tensor->shape[axis]);
        tensor_release(sub);
        return NULL;
    }
    square = tensor_pow_scalar(sub, &two, DT_FLOAT64);
    tensor_release(sub);
    sum = square ? tensor_sum(square, axis, keepdim) : NULL;
    tensor_release(square);
    var = sum ? tensor_div_scalar(sum, &len, DT_FLOAT64) : NULL;
    tensor_release(sum);
    return var;
}

/**
 * @brief Variance Σ (x_i − x̄)² / (n − ddof) le long d'un axe.
 *
 * @param caller Nom de la fonction publique pour les messages d'erreur, ou NULL.
 * @param tensor Tenseur source flottant, non vide.
 * @param ddof Degrés de liberté retirés de n (0 population, 1 échantillon).
 * @param axis Axe réduit, négatif depuis la fin.
 * @param keepdim true pour garder l'axe avec une taille de 1.
 * @return Un nouveau tenseur float64, ou NULL en cas d'échec.
 */
tensor_t *stats_var(const char *caller, const tensor_t *tensor, int64_t ddof, int axis, bool keepdim)
{
    return stats_squared_deviation(caller ? caller : "stats_var", tensor, ddof, CENTER_MEAN, 0.0, axis, keepdim);
}

/**
 * @brief Écart-type √var le long d'un axe.
 *
 * @param tensor Tenseur source flottant, non vide.
 * @param ddof Degrés de liberté retirés de n.
 * @param axis Axe réduit, négatif depuis la fin.
 * @param keepdim true pour garder l'axe avec une taille de 1.
 * @return Un nouveau tenseur float64, ou NULL en cas d'échec.
 */
tensor_t *stats_std(const tensor_t *tensor, int64_t ddof, int axis, bool keepdim)
{
    tensor_t *var = stats_var("stats_std", tensor, ddof, axis, keepdim);
    tensor_t *std;

    if (!var)
        return NULL;
    std = tensor_sqrt(var);
    tensor_release(var);
    return std;
}

/**
 * @brief Coefficient de variation σ / x̄ le long d'un axe (écart-type de population).
 *
 * @param tensor Tenseur source flottant, non vide.
 * @param axis Axe réduit, négatif depuis la fin.
 * @param keepdim true pour garder l'axe avec une taille de 1.
 * @return Un nouveau tenseur float64, ou NULL en cas d'échec.
 * @note Une moyenne nulle donne NaN ou inf.
 */
tensor_t *stats_coefficient_of_variation(const tensor_t *tensor, int axis, bool keepdim)
{
    tensor_t *std = stats_std(tensor, 0, axis, keepdim);
    tensor_t *mean;
    tensor_t *out;

    if (!std)
        return NULL;
    mean = stats_mean(tensor, axis, keepdim);
    out = mean ? tensor_div(std, mean) : NULL;
    tensor_release(mean);
    tensor_release(std);
    return out;
}
