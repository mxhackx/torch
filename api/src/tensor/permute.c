/**
 * @file
 * @brief Vues qui réordonnent les dimensions.
 */
#include "main.h"

/**
 * @brief Échange deux dimensions.
 *
 * @param tensor Tenseur source.
 * @param dim0 Première dimension.
 * @param dim1 Seconde dimension.
 * @return Une vue sur le même storage, ou NULL en cas d'échec.
 */
tensor_t *tensor_transpose(const tensor_t *tensor, uint8_t dim0, uint8_t dim1)
{
    uint64_t shape[MAX_NDIM];
    uint64_t strides[MAX_NDIM];

    if (!tensor_is_valid(tensor)){
        set_error("tensor_transpose: tensor is not valid");
        return NULL;
    }
    if (dim0 >= tensor->ndim || dim1 >= tensor->ndim){
        set_error("tensor_transpose: dims %u and %u, tensor has %u dims",
            dim0, dim1, tensor->ndim);
        return NULL;
    }
    memcpy(shape, tensor->shape, sizeof(shape));
    memcpy(strides, tensor->strides, sizeof(strides));
    shape[dim0] = tensor->shape[dim1];
    shape[dim1] = tensor->shape[dim0];
    strides[dim0] = tensor->strides[dim1];
    strides[dim1] = tensor->strides[dim0];
    return tensor_view(tensor, tensor->ndim, shape, tensor->ndim, strides,
        tensor->offset);
}

/**
 * @brief Réordonne les dimensions.
 *
 * @param tensor Tenseur source.
 * @param dims Tableau de ndim indices : la dimension i du résultat est la
 * dimension dims[i] de la source. NULL accepté si ndim vaut 0.
 * @return Une vue sur le même storage, ou NULL en cas d'échec.
 * @note Chaque dimension doit apparaître une fois.
 */
tensor_t *tensor_permute(const tensor_t *tensor, const uint8_t *dims)
{
    uint64_t shape[MAX_NDIM] = {0};
    uint64_t strides[MAX_NDIM] = {0};
    bool used[MAX_NDIM] = {false};

    if (!tensor_is_valid(tensor)){
        set_error("tensor_permute: tensor is not valid");
        return NULL;
    }
    if (tensor->ndim && !dims){
        set_error("tensor_permute: dims is NULL");
        return NULL;
    }
    for (uint8_t i = 0; i < tensor->ndim; i++){
        if (dims[i] >= tensor->ndim || used[dims[i]]){
            set_error("tensor_permute: invalid or repeated dim %u at position %u",
                dims[i], i);
            return NULL;
        }
        used[dims[i]] = true;
        shape[i] = tensor->shape[dims[i]];
        strides[i] = tensor->strides[dims[i]];
    }
    return tensor_view(tensor, tensor->ndim, shape, tensor->ndim, strides,
        tensor->offset);
}
