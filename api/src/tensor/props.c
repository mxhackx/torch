/**
 * @file
 * @brief Type, contiguïté, position de départ et accès en lecture seule.
 */
#include "main.h"

/**
 * @brief Retourne le type des éléments.
 *
 * @param tensor Tenseur.
 * @return Le dtype.
 * @note Un tenseur invalide est signalé par last_error, mais la valeur retournée ne permet pas de le distinguer d'un résultat normal.
 */
dtype_t tensor_dtype(const tensor_t *tensor)
{
    if (!tensor_is_valid(tensor)){
        set_error("tensor_dtype: tensor is not valid");
        return (-1);
    }
    return tensor->dtype;
}

/**
 * @brief Indique si les éléments sont rangés d'un seul bloc, dans l'ordre.
 *
 * @param tensor Tenseur.
 * @return true si le tenseur est contigu ; false aussi si le tenseur est invalide.
 * @note Un tenseur vide ou scalaire est contigu.
 */
bool tensor_is_contiguous(const tensor_t *tensor)
{
    uint64_t expected_stride = 1;

    if (!tensor_is_valid(tensor)){
        set_error("tensor_is_contiguous: tensor is not valid");
        return false;
    }
    if (tensor_numel(tensor) == 0)
        return true;
    if (tensor->ndim == 0)
        return true;
    for (int i = tensor->ndim - 1; i >= 0; i--){
        if (tensor->strides[i] != expected_stride){
            set_error("tensor_is_contiguous: incorrect stride, found : %" PRIu64
                " must be : %" PRIu64, tensor->strides[i], expected_stride);
            return false;
        }
        if (__builtin_mul_overflow(expected_stride, tensor->shape[i], &expected_stride)){
            set_error("tensor_is_contiguous: multiplication overflow");
            return false;
        }
    }
    return true;
}

/**
 * @brief Retourne la position du premier élément dans le storage.
 *
 * @param tensor Tenseur.
 * @return L'offset, en éléments.
 * @note Un tenseur invalide est signalé par last_error, mais la valeur
 * retournée (UINT64_MAX) peut aussi être un offset réel.
 */
uint64_t tensor_offset(const tensor_t *tensor)
{
    if (!tensor_is_valid(tensor)){
        set_error("tensor_offset: tensor is not valid");
        return (-1);
    }
    return tensor->offset;
}

/**
 * @brief Donne accès au premier élément, en lecture seule.
 *
 * @param tensor Tenseur.
 * @return Un pointeur sur le premier élément, ou NULL (tenseur invalide ou
 * vide).
 * @note Contrairement à tensor_data, l'offset du tenseur est pris en compte.
 */
const void *tensor_const_data(const tensor_t *tensor)
{
    const char *data;

    if (!tensor_is_valid(tensor)){
        set_error("tensor_const_data: tensor is not valid");
        return NULL;
    }
    data = storage_const_data(tensor->storage);
    if (!data)
        return NULL;
    return data + tensor->offset * dtype_size(tensor->dtype);
}
