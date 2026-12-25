/**
 * @file
 * @brief Produit, moyenne et moyenne pondérée d'un tenseur, le long d'un axe.
 */
#include "main.h"

/**
 * @brief Produit des éléments le long d'un axe.
 *
 * @param tensor Tenseur source.
 * @param axis Axe réduit, négatif depuis la fin.
 * @param keepdim true pour garder l'axe avec une taille de 1.
 * @return Un nouveau tenseur, ou NULL en cas d'échec.
 * @note Un axe vide donne 1. Le produit d'entiers ou de bool donne un int64.
 */
tensor_t *stats_prod(const tensor_t *tensor, int axis, bool keepdim)
{
    return tensor_reduce("stats_prod", tensor, axis, keepdim, REDUCE_PROD, 0.0);
}

/**
 * @brief Moyenne des éléments le long d'un axe.
 *
 * @param tensor Tenseur de flottants.
 * @param axis Axe réduit, négatif depuis la fin.
 * @param keepdim true pour garder l'axe avec une taille de 1.
 * @return Un nouveau tenseur, ou NULL en cas d'échec.
 * @note Un tenseur entier est refusé : utiliser tensor_cast d'abord.
 */
tensor_t *stats_mean(const tensor_t *tensor, int axis, bool keepdim)
{
    return tensor_reduce("stats_mean", tensor, axis, keepdim, REDUCE_MEAN, 0.0);
}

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
static bool weighted_sums(const char *caller, const tensor_t *tensor,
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
static tensor_t *to_float(tensor_t *tensor)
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
static bool has_zero(const tensor_t *tensor)
{
    const char *data = tensor_const_data(tensor);
    size_t size = dtype_size(tensor->dtype);

    for (size_t i = 0; i < tensor_numel(tensor); i++)
        if (READ_AS(double, data + i * size, tensor->dtype) == 0)
            return true;
    return false;
}

/**
 * @brief Moyenne pondérée le long d'un axe : somme(t * w) / somme(w).
 *
 * @param tensor Tenseur source.
 * @param weights Poids, de la même shape ou diffusables vers elle.
 * @param axis Axe réduit, négatif depuis la fin.
 * @param keepdim true pour garder l'axe avec une taille de 1.
 * @return Un nouveau tenseur flottant, ou NULL en cas d'échec.
 * @note Un poids par ligne d'une matrice (n, 3) doit avoir la shape (n, 1).
 * @note Un tenseur entier donne un résultat float64.
 * @note Une somme de poids nulle est une erreur.
 */
tensor_t *stats_average(const tensor_t *tensor, const tensor_t *weights,
    int axis, bool keepdim)
{
    tensor_t *num = NULL;
    tensor_t *den = NULL;
    tensor_t *average = NULL;

    if (!weights){
        set_error("stats_average: weights is NULL");
        return NULL;
    }
    if (!weighted_sums("stats_average", tensor, weights, axis, keepdim, &num, &den))
        return NULL;
    num = to_float(num);
    den = to_float(den);
    if (num && den && has_zero(den))
        set_error("stats_average: weights sum to zero");
    else if (num && den)
        average = tensor_div_broadcast(num, den);
    tensor_release(num);
    tensor_release(den);
    return average;
}

/**
 * @brief Vrai si au moins un élément de la ligne est non nul.
 *
 * @param tensor Tenseur source.
 * @param axis Axe réduit, négatif depuis la fin.
 * @param keepdim true pour garder l'axe avec une taille de 1.
 * @return Un nouveau tenseur bool, ou NULL en cas d'échec.
 * @note Un axe vide donne faux. Un NaN compte comme non nul.
 */
tensor_t *stats_any(const tensor_t *tensor, int axis, bool keepdim)
{
    return tensor_reduce("stats_any", tensor, axis, keepdim, REDUCE_ANY, 0.0);
}

/**
 * @brief Vrai si tous les éléments de la ligne sont non nuls.
 *
 * @param tensor Tenseur source.
 * @param axis Axe réduit, négatif depuis la fin.
 * @param keepdim true pour garder l'axe avec une taille de 1.
 * @return Un nouveau tenseur bool, ou NULL en cas d'échec.
 * @note Un axe vide donne vrai. Un NaN compte comme non nul.
 */
tensor_t *stats_all(const tensor_t *tensor, int axis, bool keepdim)
{
    return tensor_reduce("stats_all", tensor, axis, keepdim, REDUCE_ALL, 0.0);
}
