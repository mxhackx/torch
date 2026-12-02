/**
 * @file
 * @brief Création d'un tenseur à partir de données existantes.
 */
#include "main.h"

/**
 * @brief Crée un tenseur contigu qui contient une copie des données.
 *
 * @param data Données à copier, ordre ligne.
 * @param data_nbytes Taille de data, en octets.
 * @param ndim Nombre de dimensions, de 0 à MAX_NDIM.
 * @param shape Taille de chaque dimension, ordre (z, y, x).
 * @param shape_len Longueur de shape, égale à ndim.
 * @param dtype Type des éléments.
 * @return Le tenseur, ou NULL en cas d'échec.
 * @note data_nbytes doit être égal à la taille du tenseur.
 */
tensor_t *tensor_from_data(const void *data, size_t data_nbytes, uint8_t ndim,
    const uint64_t *shape, size_t shape_len, dtype_t dtype)
{
    tensor_t *tensor;
    size_t nbytes;

    if (!data && data_nbytes != 0){
        set_error("tensor_from_data: data is NULL but %zu bytes announced",
            data_nbytes);
        return NULL;
    }
    tensor = tensor_new(ndim, shape, shape_len, dtype);
    if (!tensor)
        return NULL;
    nbytes = storage_nbytes(tensor->storage);
    if (data_nbytes != nbytes){
        set_error("tensor_from_data: %zu bytes given, tensor holds %zu",
            data_nbytes, nbytes);
        tensor_release(tensor);
        return NULL;
    }
    if (nbytes > 0)
        memcpy(storage_data(tensor->storage), data, nbytes);
    return tensor;
}
