/**
 * @file
 * @brief Outils des moyennes pondérées : sommes diffusées, conversion en flottant, test de zéro.
 */
#include "main.h"

/**
 * @brief Calcule la somme des produits et la somme des poids, le long d'un axe.
 *
 * @param caller Nom de la fonction publique, pour le message d'erreur.
 * @param tensor Tenseur source.
 * @param weights Poids, diffusables vers la shape du produit.
 * @param axis Axe réduit.
 * @param keepdim true pour garder l'axe avec une taille de 1.
 * @param num Reçoit la somme de tensor * weights (NULL en cas d'échec).
 * @param den Reçoit la somme des poids (NULL en cas d'échec).
 * @return true si les deux sommes sont calculées. Elles sont alors à libérer.
 */
bool stats_weighted_sums(const char *caller, const tensor_t *tensor,
    const tensor_t *weights, int axis, bool keepdim, tensor_t **num, tensor_t **den)
{
    tensor_t *product = tensor_mul_broadcast(tensor, weights);
    tensor_t *spread = NULL;

    *num = NULL;
    *den = NULL;
    if (product)
        spread = tensor_broadcast_to(weights, product->ndim, product->shape);
    if (spread)
        *num = tensor_reduce(caller, product, axis, keepdim, REDUCE_SUM, 0.0);
    if (*num)
        *den = tensor_reduce(caller, spread, axis, keepdim, REDUCE_SUM, 0.0);
    tensor_release(spread);
    tensor_release(product);
    if (!*den){
        tensor_release(*num);
        *num = NULL;
    }
    return *den != NULL;
}

/**
 * @brief Convertit un tenseur en float64 s'il n'est pas déjà flottant.
 *
 * @param tensor Tenseur, consommé : il est libéré s'il est converti.
 * @return Le tenseur flottant, ou NULL en cas d'échec.
 */
tensor_t *stats_to_float(tensor_t *tensor)
{
    tensor_t *cast;

    if (!tensor || dtype_is_float(tensor->dtype))
        return tensor;
    cast = tensor_cast(tensor, DT_FLOAT64);
    tensor_release(tensor);
    return cast;
}

/**
 * @brief Indique si un tenseur flottant contient au moins un zéro.
 *
 * @param tensor Tenseur contigu, issu d'une réduction.
 * @return true s'il y a un zéro.
 */
bool stats_has_zero(const tensor_t *tensor)
{
    const char *data = tensor_const_data(tensor);
    size_t size = dtype_size(tensor->dtype);

    for (size_t i = 0; i < tensor_numel(tensor); i++)
        if (READ_AS(double, data + i * size, tensor->dtype) == 0)
            return true;
    return false;
}

/**
 * @brief Moyenne pondérée Σ w_i x_i / Σ w_i le long d'un axe, ou moyenne simple sans poids.
 *
 * @param caller Nom de la fonction publique, pour les messages d'erreur.
 * @param tensor Tenseur source.
 * @param weights Poids, de la même shape ou diffusables vers elle ; NULL pour des poids égaux.
 * @param axis Axe réduit, négatif depuis la fin.
 * @param keepdim true pour garder l'axe avec une taille de 1.
 * @return Un nouveau tenseur flottant, ou NULL en cas d'échec.
 * @note Un tenseur entier est converti en float64.
 * @note Une somme de poids nulle est une erreur.
 */
tensor_t *stats_weighted_mean(const char *caller, const tensor_t *tensor, const tensor_t *weights, int axis, bool keepdim)
{
    tensor_t *src = NULL;
    tensor_t *num = NULL;
    tensor_t *den = NULL;
    tensor_t *mean = NULL;

    if (!stats_check_axis(caller, tensor, &axis))
        return NULL;
    if (!weights){
        if (!dtype_is_float(tensor->dtype) && !(src = tensor_cast(tensor, DT_FLOAT64)))
            return NULL;
        mean = tensor_mean(src ? src : tensor, axis, keepdim);
        tensor_release(src);
        return mean;
    }
    if (!stats_weighted_sums(caller, tensor, weights, axis, keepdim, &num, &den))
        return NULL;
    num = stats_to_float(num);
    den = stats_to_float(den);
    if (num && den && stats_has_zero(den))
        set_error("%s: weights sum to zero", caller);
    else if (num && den)
        mean = tensor_div_broadcast(num, den);
    tensor_release(num);
    tensor_release(den);
    return mean;
}
