/**
 * @file
 * @brief Création de tenseurs : vides, de zéros, de uns, d'une valeur.
 */
#include "main.h"

/**
 * @brief Écrit la valeur 1 dans un tampon, au format d'un dtype.
 *
 * @param dtype Type des éléments.
 * @param out Tampon d'au moins 8 octets.
 */
static void write_one_value(dtype_t dtype, void *out)
{
    memset(out, 0, 8);
    switch (dtype){
    case DT_BOOL:
    case DT_UINT8:
        *(uint8_t *)out = 1;
        break;
    case DT_INT32:
        *(int32_t *)out = 1;
        break;
    case DT_INT64:
        *(int64_t *)out = 1;
        break;
    case DT_FLOAT32:
        *(float *)out = 1.0f;
        break;
    default:
        *(double *)out = 1.0;
    }
}

/**
 * @brief Crée un tenseur dont les données ne sont pas initialisées.
 *
 * @param ndim Nombre de dimensions, de 0 à MAX_NDIM.
 * @param shape Taille de chaque dimension, ordre (z, y, x).
 * @param shape_len Longueur de shape, égale à ndim.
 * @param dtype Type des éléments.
 * @return Le tenseur, ou NULL en cas d'échec.
 * @note Équivalent de tensor_new.
 */
tensor_t *tensor_empty(uint8_t ndim, const uint64_t *shape, size_t shape_len,
    dtype_t dtype)
{
    return tensor_new(ndim, shape, shape_len, dtype);
}

/**
 * @brief Crée un tenseur rempli de zéros.
 *
 * @param ndim Nombre de dimensions, de 0 à MAX_NDIM.
 * @param shape Taille de chaque dimension, ordre (z, y, x).
 * @param shape_len Longueur de shape, égale à ndim.
 * @param dtype Type des éléments.
 * @return Le tenseur, ou NULL en cas d'échec.
 */
tensor_t *tensor_zeros(uint8_t ndim, const uint64_t *shape, size_t shape_len,
    dtype_t dtype)
{
    tensor_t *tensor = tensor_new(ndim, shape, shape_len, dtype);

    if (!tensor)
        return NULL;
    if (storage_zero(tensor->storage) == -1){
        set_error("tensor_zeros: cannot zero the storage");
        tensor_release(tensor);
        return NULL;
    }
    return tensor;
}

/**
 * @brief Crée un tenseur rempli de uns.
 *
 * @param ndim Nombre de dimensions, de 0 à MAX_NDIM.
 * @param shape Taille de chaque dimension, ordre (z, y, x).
 * @param shape_len Longueur de shape, égale à ndim.
 * @param dtype Type des éléments.
 * @return Le tenseur, ou NULL en cas d'échec.
 */
tensor_t *tensor_ones(uint8_t ndim, const uint64_t *shape, size_t shape_len,
    dtype_t dtype)
{
    tensor_t *tensor = tensor_new(ndim, shape, shape_len, dtype);
    unsigned char one[8];

    if (!tensor)
        return NULL;
    write_one_value(dtype, one);
    if (storage_fill_value(tensor->storage, one, 0, dtype_size(dtype)) == -1){
        set_error("tensor_ones: cannot fill the storage");
        tensor_release(tensor);
        return NULL;
    }
    return tensor;
}

/**
 * @brief Crée un tenseur rempli avec une valeur.
 *
 * @param ndim Nombre de dimensions, de 0 à MAX_NDIM.
 * @param shape Taille de chaque dimension, ordre (z, y, x).
 * @param shape_len Longueur de shape, égale à ndim.
 * @param dtype Type des éléments.
 * @param value Valeur, de la taille d'un élément.
 * @return Le tenseur, ou NULL en cas d'échec.
 */
tensor_t *tensor_full(uint8_t ndim, const uint64_t *shape, size_t shape_len,
    dtype_t dtype, const void *value)
{
    tensor_t *tensor;

    if (!value){
        set_error("tensor_full: value is NULL");
        return NULL;
    }
    tensor = tensor_new(ndim, shape, shape_len, dtype);
    if (!tensor)
        return NULL;
    if (storage_fill_value(tensor->storage, value, 0, dtype_size(dtype))
        == -1){
        set_error("tensor_full: cannot fill the storage");
        tensor_release(tensor);
        return NULL;
    }
    return tensor;
}
