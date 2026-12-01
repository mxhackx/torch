/**
 * @file
 * @brief Validité d'un tenseur.
 */
#include "main.h"

/**
 * @brief Vérifie les invariants d'un tenseur.
 *
 * @param tensor Tenseur.
 * @return true si le tenseur est cohérent.
 */
bool tensor_is_valid(const tensor_t *tensor)
{
    void *data;
    size_t nbytes;

    if (!tensor){
        set_error("tensor_is_valid: tensor is NULL");
        return false;
    }
    if (tensor->ndim > MAX_NDIM){
        set_error("tensor_is_valid: ndim %u is greater than %d",
            tensor->ndim, MAX_NDIM);
        return false;
    }
    if (!dtype_is_valid(tensor->dtype)){
        set_error("tensor_is_valid: invalid dtype %d", (int)tensor->dtype);
        return false;
    }
    if (!tensor->storage || storage_refcount(tensor->storage) == 0){
        set_error("tensor_is_valid: storage is missing or released");
        return false;
    }
    data = storage_data(tensor->storage);
    nbytes = storage_nbytes(tensor->storage);
    if (data == NULL && nbytes != 0){
        set_error("tensor_is_valid: storage has a size but no data");
        return false;
    }
    if (data != NULL && nbytes == 0){
        set_error("tensor_is_valid: storage has data but no size");
        return false;
    }
    return check_tensor_layout(tensor);
}
