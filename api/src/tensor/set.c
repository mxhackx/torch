/**
 * @file
 * @brief Écriture d'un élément.
 */
#include "main.h"
/**
 * @brief Écrit un élément à partir de ses indices.
 *
 * @param tensor Tenseur à modifier.
 * @param indices Un indice par dimension, dans l'ordre (z, y, x) de shape ; un négatif compte depuis la fin.
 * @param indices_len Nombre d'indices, égal à ndim.
 * @param value Valeur, de la taille d'un élément ; peut se trouver dans le tenseur lui-même.
 * @return true en cas de succès ; sinon le tenseur n'est pas modifié.
 * @note L'écriture est visible par tous les tenseurs qui partagent le storage.
 */
bool tensor_set(tensor_t *tensor, const int64_t *indices, size_t indices_len, const void *value)
{
    size_t offset;

    if (!value){
        set_error("tensor_set: value is NULL");
        return false;
    }
    if (!tensor_position("tensor_set", tensor, indices, indices_len, &offset))
        return false;
    memmove((char *)storage_data(tensor->storage) + offset, value, dtype_size(tensor->dtype));
    return true;
}
