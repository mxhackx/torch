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
    size_t offset;

    if (!out){
        set_error("tensor_get: out is NULL");
        return false;
    }
    if (!tensor_position("tensor_get", tensor, indices, indices_len, &offset))
        return false;
    memcpy(out, (char *)storage_data(tensor->storage) + offset, dtype_size(tensor->dtype));
    return true;
}
