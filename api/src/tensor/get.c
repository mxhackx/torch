/**
 * @file
 * @brief Lecture d'un élément.
 */
#include "main.h"

/**
 * @brief Copie un élément dans out.
 *
 * @param tensor Tenseur.
 * @param indices Un indice par dimension, dans l'ordre (z, y, x) de shape ; un négatif compte depuis la fin.
 * @param indices_len Nombre d'indices, égal à ndim.
 * @param out Zone d'au moins la taille d'un élément.
 * @return true en cas de succès ; sinon out n'est pas modifié.
 */
bool tensor_get(const tensor_t *tensor, const int64_t *indices, size_t indices_len, void *out)
{
    void *data;
    uint64_t index;
    uint64_t displacement;
    size_t dsize;
    size_t offset;

    if (!out){
        set_error("tensor_get: out is NULL");
        return false;
    }
    if (!tensor_is_valid(tensor))
        return false;
    if (tensor_is_empty(tensor)){
        set_error("tensor_get: tensor is empty");
        return false;
    }
    if (!indices && tensor->ndim != 0){
        set_error("tensor_get: indices is NULL");
        return false;
    }
    if (indices_len != tensor->ndim || indices_len > MAX_NDIM){
        set_error("tensor_get: %zu indices given, tensor has %u dims",
            indices_len, tensor->ndim);
        return false;
    }
    data = storage_data(tensor->storage);
    if (!data){
        set_error("tensor_get: storage has no data");
        return false;
    }
    index = tensor->offset;
    for (size_t i = 0; i < indices_len; i++){
        int64_t indice = indices[i] < 0 ? indices[i] + (int64_t)tensor->shape[i] : indices[i];
        if (indice >= tensor->shape[i] || indice < 0){
            set_error("tensor_get: index %lld out of range for dim %d "
                "of size %llu", (long long)indices[i], i,
                (unsigned long long)tensor->shape[i]);
            return false;
        }
        if (__builtin_mul_overflow(indice, tensor->strides[i], &displacement)){
            set_error("tensor_get: position overflows at dim %d", i);
            return false;
        }
        if (__builtin_add_overflow(index, displacement, &index)){
            set_error("tensor_get: position overflows at dim %d", i);
            return false;
        }
    }
    dsize = dtype_size(tensor->dtype);
    if (index > SIZE_MAX / dsize){
        set_error("tensor_get: byte offset overflows");
        return false;
    }
    offset = dsize * index;
    if (offset > storage_nbytes(tensor->storage) - dsize){
        set_error("tensor_get: element is outside the storage");
        return false;
    }
    memcpy(out, (char *)data + offset, dsize);
    return true;
}
