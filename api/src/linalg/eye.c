/**
 * @file
 * @brief Matrice identité, rectangulaire ou en batch.
 */
#include "main.h"

/**
 * @brief Crée une matrice identité : des 1 sur la diagonale, des 0 ailleurs.
 *
 * @param ndim Nombre de dimensions, au moins 2.
 * @param shape Taille de chaque dimension, dans l'ordre (z, y, x). La matrice
 * est formée par les deux dernières dimensions, les précédentes forment le
 * batch.
 * @param dtype Type des éléments.
 * @return Le tenseur, ou NULL en cas d'échec.
 * @note La matrice peut être rectangulaire. Chaque matrice du batch reçoit sa
 * propre diagonale. Libérer avec tensor_release.
 */
API tensor_t *linalg_eye(uint8_t ndim, const uint64_t *shape, dtype_t dtype)
{
    tensor_t *tensor;
    uint64_t numel;
    uint64_t indices[MAX_NDIM] = {0};
    void *data;
    size_t offset;

    if (ndim < 2){
        set_error("linalg_eye: ndim must be greater or equal to 2");
        return NULL;
    }
    tensor = tensor_zeros(ndim, shape, ndim, dtype);
    if (!tensor)
        return NULL;
    data = storage_data(tensor->storage);
    numel = tensor_numel(tensor);
    for (uint64_t n = 0; n < numel; n++){
        offset = tensor_byte_offset(tensor, indices);
        if (indices[ndim - 1] == indices[ndim - 2])
            tensor_store_value((char *)data + offset, dtype, 1, 1.0);
        tensor_next_index(tensor, indices);
    }
    return tensor;
}
