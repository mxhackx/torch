/**
 * @file
 * @brief Vues qui ajoutent ou retirent des dimensions de taille 1.
 */
#include "main.h"

/**
 * @brief Ajoute une dimension de taille 1.
 *
 * @param tensor Tenseur source.
 * @param dim Position de la nouvelle dimension, de 0 à ndim inclus.
 * @return Une vue sur le même storage, ou NULL en cas d'échec.
 */
tensor_t *tensor_unsqueeze(const tensor_t *tensor, uint8_t dim)
{
    uint64_t shape[MAX_NDIM];
    uint64_t strides[MAX_NDIM];
    uint8_t from = 0;

    if (!tensor_is_valid(tensor)){
        set_error("tensor_unsqueeze: tensor is not valid");
        return NULL;
    }
    if (dim > tensor->ndim || tensor->ndim == MAX_NDIM){
        set_error("tensor_unsqueeze: cannot insert dim %u into %u dims (max %d)",
            dim, tensor->ndim, MAX_NDIM);
        return NULL;
    }
    for (uint8_t i = 0; i <= tensor->ndim; i++){
        if (i == dim){
            shape[i] = 1;
            strides[i] = dim == tensor->ndim ? 1 :
                tensor->shape[dim] * tensor->strides[dim];
            continue;
        }
        shape[i] = tensor->shape[from];
        strides[i] = tensor->strides[from++];
    }
    return tensor_view(tensor, tensor->ndim + 1, shape, tensor->ndim + 1,
        strides, tensor->offset);
}

/**
 * @brief Retire toutes les dimensions de taille 1.
 *
 * @param tensor Tenseur source.
 * @return Une vue sur le même storage, ou NULL en cas d'échec.
 * @note Un tenseur dont toutes les dimensions valent 1 devient un scalaire.
 */
tensor_t *tensor_squeeze(const tensor_t *tensor)
{
    uint64_t shape[MAX_NDIM] = {0};
    uint64_t strides[MAX_NDIM] = {0};
    uint8_t ndim = 0;

    if (!tensor_is_valid(tensor)){
        set_error("tensor_squeeze: tensor is not valid");
        return NULL;
    }
    for (uint8_t i = 0; i < tensor->ndim; i++){
        if (tensor->shape[i] == 1)
            continue;
        shape[ndim] = tensor->shape[i];
        strides[ndim++] = tensor->strides[i];
    }
    return tensor_view(tensor, ndim, shape, ndim, strides, tensor->offset);
}
