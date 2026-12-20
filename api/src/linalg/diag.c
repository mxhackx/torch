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
 * @brief Convertit le décalage k en ligne et colonne de départ.
 *
 * @param k Décalage de la diagonale (positif : au-dessus, négatif : en dessous).
 * @param r0 Reçoit la ligne de départ (|k| si k < 0, sinon 0).
 * @param c0 Reçoit la colonne de départ (k si k > 0, sinon 0).
 * @note Sûr pour INT64_MIN : la valeur absolue est calculée en non signé.
 */
static void diag_offsets(int64_t k, uint64_t *r0, uint64_t *c0)
{
    uint64_t abs_k = k < 0 ? 0 - (uint64_t)k : (uint64_t)k;

    *r0 = k < 0 ? abs_k : 0;
    *c0 = k > 0 ? abs_k : 0;
}

/**
 * @brief Compte les éléments d'une diagonale décalée.
 *
 * @param rows Nombre de lignes de la matrice.
 * @param cols Nombre de colonnes de la matrice.
 * @param r0 Ligne de départ.
 * @param c0 Colonne de départ.
 * @return Le nombre d'éléments, 0 si la diagonale sort de la matrice.
 */
static uint64_t diag_len(uint64_t rows, uint64_t cols, uint64_t r0, uint64_t c0)
{
    if (r0 >= rows || c0 >= cols)
        return 0;
    return my_min(rows - r0, cols - c0);
}

/**
 * @brief Construit la matrice carrée qui porte un vecteur sur sa diagonale k.
 *
 * @param tensor Vecteur valide.
 * @param k Décalage de la diagonale.
 * @return Une matrice (n + |k|) x (n + |k|), NULL en cas d'échec.
 */
static tensor_t *diag_from_vector(const tensor_t *tensor, int64_t k)
{
    tensor_t *diag;
    const void *tensor_data = storage_const_data(tensor->storage);
    void *diag_data;
    uint64_t indices[MAX_NDIM] = {0};
    uint64_t n = tensor->shape[0];
    uint64_t r0;
    uint64_t c0;
    uint64_t side;
    size_t dsize = dtype_size(tensor->dtype);

    diag_offsets(k, &r0, &c0);
    if (r0 + c0 > UINT64_MAX - n){
        set_error("linalg_diag: k is too large");
        return NULL;
    }
    side = n + r0 + c0;
    diag = tensor_zeros(2, (const uint64_t[]){side, side}, 2, tensor->dtype);
    if (!diag)
        return NULL;
    diag_data = storage_data(diag->storage);
    for (uint64_t i = 0; i < n; i++){
        indices[0] = i + r0;
        indices[1] = i + c0;
        memmove((char *)diag_data + tensor_byte_offset(diag, indices),
            (const char *)tensor_data + tensor_byte_offset(tensor, (const uint64_t[]){i}), dsize);
    }
    return diag;
}

/**
 * @brief Convertit entre un vecteur et une matrice diagonale.
 *
 * @param tensor Tenseur valide de 1 ou 2 dimensions.
 * @param k Décalage de la diagonale : 0 pour la principale, positif au-dessus,
 * négatif en dessous.
 * @return Pour un vecteur de n éléments, une matrice (n + |k|) carrée avec le
 * vecteur sur la diagonale k. Pour une matrice, le vecteur de sa diagonale k
 * (vide si k sort de la matrice). NULL en cas d'échec.
 * @note Libérer avec tensor_release.
 */
tensor_t *linalg_diag(const tensor_t *tensor, int64_t k)
{
    tensor_t *diag;
    const void *tensor_data;
    void *diag_data;
    uint64_t indices[MAX_NDIM] = {0};
    uint64_t r0;
    uint64_t c0;
    uint64_t len;
    size_t dsize;

    if (!tensor_is_valid("linalg_diag", tensor)){
        set_error("linalg_diag: invalid tensor");
        return NULL;
    }
    if (tensor->ndim != 2 && tensor->ndim != 1){
        set_error("linalg_diag: ndim must be 1 or 2");
        return NULL;
    }
    if (tensor->ndim == 1)
        return diag_from_vector(tensor, k);
    dsize = dtype_size(tensor->dtype);
    tensor_data = storage_const_data(tensor->storage);
    diag_offsets(k, &r0, &c0);
    len = diag_len(tensor->shape[0], tensor->shape[1], r0, c0);
    diag = tensor_new(1, (const uint64_t[]){len}, 1, tensor->dtype);
    if (!diag)
        return NULL;
    diag_data = storage_data(diag->storage);
    for (uint64_t i = 0; i < len; i++){
        indices[0] = i + r0;
        indices[1] = i + c0;
        memmove((char *)diag_data + tensor_byte_offset(diag, (const uint64_t[]){i}),
            (const char *)tensor_data + tensor_byte_offset(tensor, indices), dsize);
    }
    return diag;
}

/**
 * @brief Extrait la diagonale k des matrices formées par les deux dernières
 * dimensions.
 *
 * @param tensor Tenseur valide d'au moins 2 dimensions.
 * @param k Décalage de la diagonale : 0 pour la principale, positif au-dessus,
 * négatif en dessous.
 * @return Un tenseur dont les dimensions de tête sont conservées et dont la
 * dernière vaut la longueur de la diagonale (0 si k sort de la matrice).
 * NULL en cas d'échec.
 * @note Libérer avec tensor_release.
 */
tensor_t *linalg_diagonal(const tensor_t *tensor, int64_t k)
{
    tensor_t *diagonal;
    const void *tensor_data;
    void *diagonal_data;
    uint64_t numel;
    uint64_t indices[MAX_NDIM] = {0};
    uint64_t src[MAX_NDIM];
    uint64_t r0;
    uint64_t c0;
    size_t offset_diag;
    size_t offset_tensor;
    size_t dsize;
    size_t len;
    uint64_t shape[MAX_NDIM];

    if (!tensor_is_valid("linalg_diagonal", tensor)){
        set_error("linalg_diagonal: tensor is not valid");
        return NULL;
    }
    if (tensor->ndim < 2){
        set_error("linalg_diagonal: ndim must be greater or equal to 2");
        return NULL;
    }
    diag_offsets(k, &r0, &c0);
    len = diag_len(tensor->shape[tensor->ndim - 2], tensor->shape[tensor->ndim - 1], r0, c0);
    numel = len;
    for (int i = 0; i < tensor->ndim - 2; i++){
        shape[i] = tensor->shape[i];
        numel *= shape[i];
    }
    shape[tensor->ndim - 2] = len;
    diagonal = tensor_new(tensor->ndim - 1, shape, tensor->ndim - 1, tensor->dtype);
    if (!diagonal)
        return NULL;
    tensor_data = storage_const_data(tensor->storage);
    diagonal_data = storage_data(diagonal->storage);
    dsize = dtype_size(tensor->dtype);
    for (uint64_t n = 0; n < numel; n++){
        memcpy(src, indices, sizeof(src));
        src[tensor->ndim - 2] = indices[tensor->ndim - 2] + r0;
        src[tensor->ndim - 1] = indices[tensor->ndim - 2] + c0;
        offset_tensor = tensor_byte_offset(tensor, src);
        offset_diag = tensor_byte_offset(diagonal, indices);
        memmove((char *)diagonal_data + offset_diag, (const char *)tensor_data + offset_tensor, dsize);
        tensor_next_index(diagonal, indices);
    }
    return diagonal;
}
