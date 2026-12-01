#include "main.h"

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

const uint64_t *tensor_shape(const tensor_t *tensor)
{
    if (!tensor){
        set_error("tensor_shape: tensor is NULL");
        return NULL;
    }
    return tensor->shape;
}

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
