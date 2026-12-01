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
    size_t numel = 1;

    if (!tensor){
        set_error("tensor_numel: tensor is NULL");
        return (0);
    }
    if (tensor->ndim > MAX_NDIM){
        set_error("tensor_numel: ndim %u is greater than %d",
            tensor->ndim, MAX_NDIM);
        return (0);
    }
    for (uint8_t i = 0; i < tensor->ndim; i++){
        if (tensor->shape[i] == 0)
            return (0);
        if (tensor->shape[i] > SIZE_MAX / numel){
            set_error("tensor_numel: numel overflow");
            return (0);
        }
        numel *= tensor->shape[i];
    }
    return numel;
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
    void *data;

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
