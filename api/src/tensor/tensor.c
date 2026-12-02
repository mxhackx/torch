/**
 * @file
 * @brief Libération d'un tenseur.
 */
#include "main.h"

/**
 * @brief Libère un tenseur et rend sa référence au storage.
 *
 * @param tensor Tenseur.
 * @note NULL est ignoré.
 */
void tensor_release(tensor_t *tensor)
{
    if (!tensor)
        return;
    storage_release(tensor->storage);
    free(tensor);
}

/**
 * @brief Libère un pointeur et retourne NULL.
 *
 * @param data Mémoire à libérer, NULL accepté.
 * @return NULL.
 */
void *free_and_return_null(void *data)
{
    free(data);
    return NULL;
}
