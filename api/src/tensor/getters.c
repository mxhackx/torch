/**
 * @file
 * @brief Accès aux données et aux propriétés d'un tenseur : données, dimensions, strides, tailles.
 */
#include "main.h"

/**
 * @brief Donne accès aux données en lecture et écriture.
 *
 * @param tensor Tenseur.
 * @return Les données, ou NULL (tenseur invalide ou vide).
 */
void *tensor_data(tensor_t *tensor)
{
    if (!tensor_is_valid(tensor)){
        set_error("tensor_data: tensor is not valid");
        return NULL;
    }
    return storage_data(tensor->storage);
}

/**
 * @brief Retourne le nombre de dimensions.
 *
 * @param tensor Tenseur.
 * @return Le nombre de dimensions.
 * @note Un tenseur invalide est signalé par last_error, mais la valeur retournée ne permet pas de le distinguer d'un résultat normal.
 */
uint8_t tensor_ndim(const tensor_t *tensor)
{
    if (!tensor_is_valid(tensor)){
        set_error("tensor_ndim: tensor is not valid");
        return (-1);
    }
    return tensor->ndim;
}

/**
 * @brief Retourne le pas de chaque dimension, en éléments.
 *
 * @param tensor Tenseur.
 * @return Le tableau interne.
 * @note Un tenseur invalide est signalé par last_error, mais la valeur retournée ne permet pas de le distinguer d'un résultat normal.
 */
const uint64_t *tensor_strides(const tensor_t *tensor)
{
    if (!tensor_is_valid(tensor)){
        set_error("tensor_strides: tensor is not valid");
        return (-1);
    }
    return tensor->strides;
}

/**
 * @brief Retourne la taille des données en octets.
 *
 * @param tensor Tenseur.
 * @return La taille en octets.
 * @note Un tenseur invalide est signalé par last_error, mais la valeur retournée ne permet pas de le distinguer d'un résultat normal.
 */
size_t tensor_nbytes(const tensor_t *tensor)
{
    if (!tensor_is_valid(tensor)){
        set_error("tensor_nbytes: tensor is not valid");
        return (-1);
    }
    return storage_nbytes(tensor->storage);
}

/**
 * @brief Retourne la taille d'un élément en octets.
 *
 * @param tensor Tenseur.
 * @return La taille d'un élément.
 * @note Un tenseur invalide est signalé par last_error, mais la valeur retournée ne permet pas de le distinguer d'un résultat normal.
 */
size_t tensor_itemsize(const tensor_t *tensor)
{
    if (!tensor_is_valid(tensor)){
        set_error("tensor_itemsize: tensor is not valid");
        return (-1);
    }
    return dtype_size(tensor->dtype);
}
