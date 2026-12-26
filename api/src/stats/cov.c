/**
 * @file
 * @brief Moyennes géométrique, harmonique et quadratique, et variance pondérée.
 */
#include "main.h"
/**
 * @brief Vérifie que le tenseur et l'axe sont valides et que tous les éléments sont strictement positifs.
 *
 * @param caller Nom de la fonction publique, pour le message d'erreur.
 * @param tensor Tenseur source.
 * @param axis Axe, négatif depuis la fin ; reçoit l'axe positif.
 * @return true si tout est valide, false sinon (un message est écrit).
 * @note Un NaN n'est pas strictement positif.
 */
static bool check_positive(const char *caller, const tensor_t *tensor, int *axis)
{
    tensor_t *count;
    const int64_t *data;
    bool positive = true;

    if (!stats_check_axis(caller, tensor, axis))
        return false;
    count = tensor_reduce(caller, tensor, *axis, true, REDUCE_GREATER, 0.0);
    if (!count)
        return false;
    data = tensor_const_data(count);
    for (size_t i = 0; i < tensor_numel(count); i++)
        positive = positive && (uint64_t)data[i] == tensor->shape[*axis];
    tensor_release(count);
    if (!positive)
        set_error("%s: values must be strictly positive", caller);
    return positive;
}

/**
 * @brief Moyenne géométrique exp(Σ w_i ln x_i / Σ w_i) le long d'un axe.
 *
 * @param tensor Tenseur source, éléments strictement positifs.
 * @param weights Poids (effectifs), de la même shape ou diffusables vers elle ; NULL pour des poids égaux.
 * @param axis Axe réduit, négatif depuis la fin.
 * @param keepdim true pour garder l'axe avec une taille de 1.
 * @return Un nouveau tenseur flottant, ou NULL en cas d'échec.
 * @note Un tenseur entier est converti en float64 avant le logarithme.
 * @note Une somme de poids nulle est une erreur.
 */
tensor_t *stats_gmean(const tensor_t *tensor, const tensor_t *weights, int axis, bool keepdim)
{
    tensor_t *src = NULL;
    tensor_t *ln = NULL;
    tensor_t *mean = NULL;
    tensor_t *gmean = NULL;

    if (!check_positive("stats_gmean", tensor, &axis))
        return NULL;
    if (!dtype_is_float(tensor->dtype) && !(src = tensor_cast(tensor, DT_FLOAT64)))
        return NULL;
    ln = tensor_log(src ? src : tensor);
    mean = ln ? stats_weighted_mean("stats_gmean", ln, weights, axis, keepdim) : NULL;
    gmean = mean ? tensor_exp(mean) : NULL;
    tensor_release(src);
    tensor_release(ln);
    tensor_release(mean);
    return gmean;
}

/**
 * @brief Inverse élément par élément 1 / x, en flottant.
 *
 * @param caller Nom de la fonction publique, pour le message d'erreur.
 * @param tensor Tenseur source.
 * @return Un nouveau tenseur float64 (ou flottant de la source), ou NULL en cas d'échec.
 * @note Le scalaire est un float64 : un tenseur entier donne une division flottante.
 */
static tensor_t *reciprocal(const char *caller, const tensor_t *tensor)
{
    double one = 1.0;

    return tensor_scalar(caller, tensor, &one, DT_FLOAT64, OP_DIV, NULL, true);
}

/**
 * @brief Moyenne harmonique Σ w_i / Σ (w_i / x_i) le long d'un axe.
 *
 * @param tensor Tenseur source, éléments strictement positifs.
 * @param weights Poids (effectifs), de la même shape ou diffusables vers elle ; NULL pour des poids égaux.
 * @param axis Axe réduit, négatif depuis la fin.
 * @param keepdim true pour garder l'axe avec une taille de 1.
 * @return Un nouveau tenseur flottant, ou NULL en cas d'échec.
 * @note Une somme de poids nulle est une erreur.
 */
tensor_t *stats_hmean(const tensor_t *tensor, const tensor_t *weights, int axis, bool keepdim)
{
    tensor_t *inv = NULL;
    tensor_t *mean = NULL;
    tensor_t *hmean = NULL;

    if (!check_positive("stats_hmean", tensor, &axis))
        return NULL;
    inv = reciprocal("stats_hmean", tensor);
    mean = inv ? stats_weighted_mean("stats_hmean", inv, weights, axis, keepdim) : NULL;
    hmean = mean ? reciprocal("stats_hmean", mean) : NULL;
    tensor_release(inv);
    tensor_release(mean);
    return hmean;
}

/**
 * @brief Moyenne quadratique √(Σ w_i x_i² / Σ w_i) le long d'un axe.
 *
 * @param tensor Tenseur source non vide.
 * @param weights Poids (effectifs), de la même shape ou diffusables vers elle ; NULL pour des poids égaux.
 * @param axis Axe réduit, négatif depuis la fin.
 * @param keepdim true pour garder l'axe avec une taille de 1.
 * @return Un nouveau tenseur flottant, ou NULL en cas d'échec.
 * @note Un tenseur entier est converti en float64 avant l'élévation au carré.
 * @note Une somme de poids nulle est une erreur.
 */
tensor_t *stats_qmean(const tensor_t *tensor, const tensor_t *weights, int axis, bool keepdim)
{
    tensor_t *src = NULL;
    tensor_t *square = NULL;
    tensor_t *mean = NULL;
    tensor_t *qmean = NULL;

    if (!stats_check_axis("stats_qmean", tensor, &axis))
        return NULL;
    if (!dtype_is_float(tensor->dtype) && !(src = tensor_cast(tensor, DT_FLOAT64)))
        return NULL;
    square = tensor_mul(src ? src : tensor, src ? src : tensor);
    mean = square ? stats_weighted_mean("stats_qmean", square, weights, axis, keepdim) : NULL;
    qmean = mean ? tensor_sqrt(mean) : NULL;
    tensor_release(src);
    tensor_release(square);
    tensor_release(mean);
    return qmean;
}

/**
 * @brief Vérifie que chaque somme de poids dépasse ddof.
 *
 * @param caller Nom de la fonction publique, pour le message d'erreur.
 * @param den Sommes de poids flottantes, contiguës (issues d'une réduction).
 * @param ddof Degrés de liberté retirés.
 * @return true si toutes les sommes sont > ddof, false sinon (un message est écrit).
 * @note Un NaN n'est pas supérieur à ddof.
 */
static bool check_dof(const char *caller, const tensor_t *den, int64_t ddof)
{
    const char *data = tensor_const_data(den);
    size_t size = dtype_size(den->dtype);
    double sum;

    for (size_t i = 0; i < tensor_numel(den); i++){
        sum = READ_AS(double, data + i * size, den->dtype);
        if (!(sum > (double)ddof)){
            set_error("%s: sum of weights got %g must be > ddof got %" PRId64, caller, sum, ddof);
            return false;
        }
    }
    return true;
}

/**
 * @brief Variance pondérée Σ w_i (x_i − x̄)² / (Σ w_i − ddof) le long d'un axe.
 *
 * @param tensor Tenseur source non vide.
 * @param weights Poids (effectifs), de la même shape ou diffusables vers elle ; NULL pour des poids égaux (stats_var).
 * @param ddof Degrés de liberté retirés de Σ w_i ; Σ w_i − ddof doit être > 0.
 * @param axis Axe réduit, négatif depuis la fin.
 * @param keepdim true pour garder l'axe avec une taille de 1.
 * @return Un nouveau tenseur flottant, ou NULL en cas d'échec.
 * @note x̄ est la moyenne pondérée (stats_average).
 * @note Un tenseur entier est converti en float64.
 */
tensor_t *stats_weighted_var(const tensor_t *tensor, const tensor_t *weights, int64_t ddof, int axis, bool keepdim)
{
    const char *caller = "stats_weighted_var";
    tensor_t *src = NULL;
    tensor_t *mean = NULL;
    tensor_t *dev = NULL;
    tensor_t *square = NULL;
    tensor_t *num = NULL;
    tensor_t *den = NULL;
    tensor_t *dof_den = NULL;
    tensor_t *out = NULL;
    double dof = (double)ddof;

    if (!weights)
        return stats_var(caller, tensor, ddof, axis, keepdim);
    if (!stats_check_axis(caller, tensor, &axis))
        return NULL;
    if (!dtype_is_float(tensor->dtype) && !(src = tensor_cast(tensor, DT_FLOAT64)))
        return NULL;
    mean = stats_weighted_mean(caller, src ? src : tensor, weights, axis, true);
    dev = mean ? tensor_sub_broadcast(src ? src : tensor, mean) : NULL;
    square = dev ? tensor_mul(dev, dev) : NULL;
    if (square && stats_weighted_sums(caller, square, weights, axis, keepdim, &num, &den)){
        den = stats_to_float(den);
        num = stats_to_float(num);
        if (den && num && check_dof(caller, den, ddof))
            dof_den = tensor_sub_scalar(den, &dof, DT_FLOAT64);
        out = dof_den ? tensor_div_broadcast(num, dof_den) : NULL;
    }
    tensor_release(src);
    tensor_release(mean);
    tensor_release(dev);
    tensor_release(square);
    tensor_release(num);
    tensor_release(den);
    tensor_release(dof_den);
    return out;
}
