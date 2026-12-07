/**
 * @file
 * @brief Remplissage d'un tenseur avec une valeur.
 */
#include "main.h"

/**
 * @brief Remplit tous les éléments d'un tenseur avec une valeur.
 *
 * @param tensor Tenseur.
 * @param value Valeur, de la taille d'un élément.
 * @return true en cas de succès, false sinon.
 * @note Fonctionne aussi sur une vue : seuls ses éléments sont écrits.
 */
bool tensor_fill(tensor_t *tensor, const void *value)
{
    uint64_t indices[MAX_NDIM] = {0};
    uint64_t displacement = 0;
    uint64_t numel;
    size_t itemsize;
    size_t byte_offset;
    uint8_t i;
    char *data;

    if (!tensor_is_valid(tensor))
        return false;
    if (!value){
        set_error("tensor_fill: value is NULL");
        return false;
    }
    numel = tensor_numel(tensor);
    if (numel == 0)
        return true;
    itemsize = dtype_size(tensor->dtype);
    data = storage_data(tensor->storage);
    if (!data){
        set_error("tensor_fill: storage has no data");
        return false;
    }
    for (uint64_t n = 0; n < numel; n++){
        displacement = 0;
        for (i = 0; i < tensor->ndim; i++)
            displacement += indices[i] * tensor->strides[i];
        if (__builtin_add_overflow(displacement, tensor->offset, &displacement) ||
            __builtin_mul_overflow(displacement, itemsize, &byte_offset)){
            set_error("tensor_fill: offset overflow");
            return false;
        }
        memcpy(data + byte_offset, value, itemsize);
        for (i = tensor->ndim; i > 0; i--){
            uint8_t dim = i - 1;

            indices[dim]++;
            if (indices[dim] < tensor->shape[dim])
                break;
            indices[dim] = 0;
        }
    }
    return true;
}

/**
 * @brief Met tous les éléments d'un tenseur à 0.
 *
 * @param tensor Tenseur.
 * @return true en cas de succès, false sinon.
 * @note Sur une vue, seuls ses éléments sont mis à 0.
 */
bool tensor_zero(tensor_t *tensor)
{
    const uint64_t zero = 0;

    if (!tensor_is_valid(tensor)){
        set_error("tensor_zero: tensor is not valid");
        return false;
    }
    return tensor_fill(tensor, &zero);
}
