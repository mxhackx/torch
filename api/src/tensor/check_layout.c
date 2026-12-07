/**
 * @file
 * @brief Vérification du layout d'un tenseur par rapport à son storage.
 */
#include "main.h"

/**
 * @brief Vérifie que tous les éléments accessibles tiennent dans le storage.
 *
 * @param tensor Tenseur dont ndim, dtype et storage sont déjà vérifiés.
 * @return true si le layout est cohérent.
 * @note Appelée seulement par tensor_is_valid.
 * @note À revérifier.
 */
bool check_tensor_layout(const tensor_t *tensor)
{
    uint64_t min_index = tensor->offset;
    uint64_t max_index = tensor->offset;
    uint64_t displacement = 0;
    uint64_t dim = 0;
    size_t itemsize = dtype_size(tensor->dtype);
    size_t nbytes = storage_nbytes(tensor->storage);
    bool empty = false;

    for (uint8_t i = 0; i < tensor->ndim; i++){
        dim = tensor->shape[i];

        if (dim == 0){
            empty = true;
            continue;
        }
        if (tensor->strides[i] == 0 || dim == 1)
            continue;
        if (dim - 1 > INT64_MAX){
            set_error("tensor_is_valid: dim %u is too large", i);
            return false;
        }
        if (tensor->strides[i] > 0){
            if ((uint64_t)tensor->strides[i] >
                UINT64_MAX / (dim - 1)){
                set_error("tensor_is_valid: layout overflows at dim %u", i);
                return false;
            }
            displacement = (dim - 1) * tensor->strides[i];
            if (max_index > UINT64_MAX - displacement){
                set_error("tensor_is_valid: layout overflows at dim %u", i);
                return false;
            }
            max_index += displacement;
        } else {
            uint64_t abs_stride =
                (uint64_t)(-(tensor->strides[i] + 1)) + 1;

            if (abs_stride > UINT64_MAX / (dim - 1)){
                set_error("tensor_is_valid: layout overflows at dim %u", i);
                return false;
            }
            displacement = (dim - 1) * abs_stride;
            if (min_index < displacement){
                set_error("tensor_is_valid: dim %u reaches before the storage",
                    i);
                return false;
            }
            min_index -= displacement;
        }
    }
    if (empty){
        if (nbytes != 0)
            set_error("tensor_is_valid: empty tensor with %zu bytes",
                nbytes);
        return nbytes == 0;
    }
    if (itemsize == 0 || max_index == UINT64_MAX){
        set_error("tensor_is_valid: last element index overflows");
        return false;
    }
    if (max_index + 1 > SIZE_MAX / itemsize){
        set_error("tensor_is_valid: size in bytes overflows");
        return false;
    }
    if ((size_t)(max_index + 1) * itemsize > nbytes){
        set_error("tensor_is_valid: layout exceeds the storage "
            "(%zu bytes)", nbytes);
        return false;
    }
    return true;
}
