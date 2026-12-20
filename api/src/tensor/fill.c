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
    uint64_t numel;
    size_t itemsize;
    char *data;

    if (!tensor_is_valid("tensor_fill", tensor))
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
    for (uint64_t n = 0; n < numel; n++){
        memcpy(data + tensor_byte_offset(tensor, indices), value, itemsize);
        tensor_next_index(tensor, indices);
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

    if (!tensor_is_valid("tensor_zero", tensor))
        return false;
    return tensor_fill(tensor, &zero);
}
