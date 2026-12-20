/**
 * @file
 * @brief Position en octets d'un élément à partir de ses indices.
 */
#include "main.h"

/**
 * @brief Vérifie des indices et donne la position de l'élément dans le storage.
 *
 * @param caller Nom de la fonction appelante, pour le message d'erreur.
 * @param t Tenseur.
 * @param indices Un indice par dimension, dans l'ordre (z, y, x) de shape ; un négatif compte depuis la fin.
 * @param len Nombre d'indices, égal à ndim.
 * @param byte_offset Reçoit la position de l'élément, en octets depuis le début du storage.
 * @return true en cas de succès ; sinon byte_offset n'est pas modifié.
 * @note Utilisée par tensor_get et tensor_set.
 */
bool tensor_position(const char *caller, const tensor_t *t, const int64_t *indices,
    size_t len, size_t *byte_offset)
{
    uint64_t pos[MAX_NDIM];

    if (!tensor_is_valid(caller, t))
        return false;
    if (tensor_is_empty(t)){
        set_error("%s: tensor is empty", caller);
        return false;
    }
    if (len != t->ndim || (!indices && t->ndim)){
        set_error("%s: %zu indices given, tensor has %u dims (or indices is NULL)",
            caller, len, t->ndim);
        return false;
    }
    for (size_t i = 0; i < len; i++){
        int64_t k = indices[i] < 0 ? indices[i] + (int64_t)t->shape[i] : indices[i];

        if (k < 0 || (uint64_t)k >= t->shape[i]){
            set_error("%s: index %lld out of range for dim %zu of size %llu",
                caller, (long long)indices[i], i, (unsigned long long)t->shape[i]);
            return false;
        }
        pos[i] = (uint64_t)k;
    }
    *byte_offset = tensor_byte_offset(t, pos);
    return true;
}
