/**
 * @file
 * @brief Vecteur vers matrice diagonale, et diagonale d'une matrice.
 */
#include "main.h"

/**
 * @brief Donne la plus petite de deux valeurs.
 *
 * @param x Première valeur.
 * @param y Deuxième valeur.
 * @return La plus petite des deux.
 */
uint64_t my_min(uint64_t x, uint64_t y)
{
    return x < y ? x : y;
}

/**
 * @brief Donne la plus grande de deux valeurs.
 *
 * @param x Première valeur.
 * @param y Deuxième valeur.
 * @return La plus grande des deux.
 */
uint64_t my_max(uint64_t x, uint64_t y)
{
    return x > y ? x : y;
}

/**
 * @brief Convertit entre un vecteur et une matrice diagonale.
 *
 * @param tensor Tenseur valide de 1 ou 2 dimensions.
 * @param k Réservé, pas encore utilisé : seule la diagonale principale compte.
 * @return Pour un vecteur de n éléments, une matrice n x n avec le vecteur sur
 * la diagonale. Pour une matrice, un vecteur de min(lignes, colonnes) éléments
 * avec sa diagonale. NULL en cas d'échec.
 * @note Libérer avec tensor_release.
 */
tensor_t *linalg_diag(const tensor_t *tensor, int64_t k)
{
    tensor_t *diag;
    const void *tensor_data;
    void *diag_data;
    size_t numel;
    uint64_t indices[MAX_NDIM] = {0};
    size_t offset_diag;
    size_t offset_tensor;
    size_t dsize;
    size_t len;

    if (!tensor_is_valid(tensor)){
        set_error("linalg_diag: invalid tensor");
        return NULL;
    }
    if (tensor->ndim != 2 && tensor->ndim != 1){
        set_error("linalg_diag: ndim must be 1 or 2");
        return NULL;
    }
    dsize = dtype_size(tensor->dtype);
    tensor_data = storage_const_data(tensor->storage);
    if (tensor->ndim == 1){
        numel = tensor_numel(tensor);
        diag = tensor_zeros(2, (const uint64_t[]){tensor->shape[0], tensor->shape[0]}, 2, tensor->dtype);
        if (!diag)
            return NULL;
        diag_data = storage_data(diag->storage);
        for (uint64_t n = 0; n < numel; n++){
            indices[0] = n;
            indices[1] = n;
            offset_diag = tensor_byte_offset(diag, indices);
            offset_tensor = tensor_byte_offset(tensor, (const uint64_t []){n});
            memmove((char *)diag_data + offset_diag, (const char *)tensor_data + offset_tensor, dsize);
        }
        return diag;
    }
    len = my_min(tensor->shape[0], tensor->shape[1]);
    diag = tensor_zeros(1, (const uint64_t []){len}, 1, tensor->dtype);
    if (!diag)
        return NULL;
    diag_data = storage_data(diag->storage);
    for (; indices[0] < len; indices[0]++, indices[1]++){
        offset_tensor = tensor_byte_offset(tensor, indices);
        offset_diag = tensor_byte_offset(diag, (const uint64_t[]){indices[0]});
        memmove((char *)diag_data + offset_diag, (const char *)tensor_data + offset_tensor, dsize);
    }
    return diag;
}

