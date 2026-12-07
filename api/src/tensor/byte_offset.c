/**
 * @file
 * @brief Position d'un élément dans le storage, et passage au suivant.
 */
#include "main.h"

/**
 * @brief Donne la position d'un élément dans le storage, en octets.
 *
 * @param tensor Tenseur valide.
 * @param indices Indices de l'élément, un par dimension.
 * @return La position en octets.
 */
size_t tensor_byte_offset(const tensor_t *tensor, const uint64_t *indices)
{
    size_t position = tensor->offset;

    for (uint8_t i = 0; i < tensor->ndim; i++)
        position += indices[i] * tensor->strides[i];
    return position * dtype_size(tensor->dtype);
}

/**
 * @brief Passe à l'élément suivant, dans l'ordre du dernier indice au premier.
 *
 * @param tensor Tenseur valide.
 * @param indices Indices courants, un par dimension, modifiés sur place.
 * @note Après le dernier élément, tous les indices reviennent à 0.
 */
void tensor_next_index(const tensor_t *tensor, uint64_t *indices)
{
    for (int d = tensor->ndim - 1; d >= 0; d--){
        if (++indices[d] != tensor->shape[d])
            return;
        indices[d] = 0;
    }
}

/**
 * @brief Donne la plage d'octets du storage touchée par un tenseur.
 *
 * @param tensor Tenseur valide et non vide.
 * @param first Premier octet touché.
 * @param last Dernier octet touché, inclus.
 */
void tensor_byte_range(const tensor_t *tensor, size_t *first, size_t *last)
{
    size_t itemsize = dtype_size(tensor->dtype);
    size_t extent = 0;

    for (uint8_t i = 0; i < tensor->ndim; i++)
        extent += (tensor->shape[i] - 1) * tensor->strides[i];
    *first = tensor->offset * itemsize;
    *last = (tensor->offset + extent + 1) * itemsize - 1;
}
