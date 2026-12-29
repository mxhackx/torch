/**
 * @file
 * @brief Nombre d'éléments, forme et vacuité d'un tenseur.
 */
#include "main.h"

/**
 * @brief Retourne le nombre d'éléments.
 *
 * @param tensor Tenseur.
 * @return Le nombre d'éléments ; 0 si vide ou en cas d'erreur.
 */
size_t tensor_numel(const tensor_t *tensor)
{
    if (!tensor){
        set_error("tensor_numel: tensor is NULL");
        return (0);
    }
    return tensor->numel;
}

/**
 * @brief Retourne la taille de chaque dimension.
 *
 * @param tensor Tenseur.
 * @return Le tableau interne, ou NULL si tensor est NULL.
 */
const uint64_t *tensor_shape(const tensor_t *tensor)
{
    if (!tensor){
        set_error("tensor_shape: tensor is NULL");
        return NULL;
    }
    return tensor->shape;
}

/**
 * @brief Indique si une dimension vaut 0.
 *
 * @param tensor Tenseur.
 * @return true si le tenseur n'a aucun élément ; false aussi en cas d'erreur.
 */
bool tensor_is_empty(const tensor_t * tensor)
{
    if (!tensor){
        set_error("tensor_is_empty: tensor is NULL");
        return false;
    }
    if (tensor->ndim > MAX_NDIM){
        set_error("tensor_is_empty: ndim %u is greater than %d",
            tensor->ndim, MAX_NDIM);
        return false;
    }
    for (int i = 0; i < tensor->ndim; i++){
        if (tensor->shape[i] == 0)
            return true;
    }
    return false;
}
