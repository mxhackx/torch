/**
 * @file
 * @brief Contiguïté d'un tenseur.
 */
#include "main.h"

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

    if (!tensor_is_valid("tensor_is_contiguous", tensor)){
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
