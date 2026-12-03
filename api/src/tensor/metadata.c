/**
 * @file
 * @brief Type, position de départ et accès en lecture seule d'un tenseur.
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
