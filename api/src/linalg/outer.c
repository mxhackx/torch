/**
 * @file
 * @brief Produit extérieur de deux vecteurs, ou de deux lots de vecteurs.
 */
#include "main.h"

/**
 * @brief Écrit une ligne du résultat : a[..., i] * b[..., j] pour chaque j.
 *
 * @param a Premier opérande, de forme (..., m).
 * @param b Second opérande, de forme (..., n).
 * @param outer Résultat, de forme (..., m, n).
 * @param indices Indice de l'élément courant de a (ndim valeurs, le dernier est i).
 * @param promoted Dtype du résultat.
 * @return true si toute la ligne a été écrite, false si apply_op a échoué.
 */
static bool outer_row(const tensor_t *a, const tensor_t *b, tensor_t *outer,
    const uint64_t *indices, dtype_t promoted)
{
    const char *a_data = storage_const_data(a->storage);
    const char *b_data = storage_const_data(b->storage);
    char *o_data = storage_data(outer->storage);
    const char *pa = a_data + tensor_byte_offset(a, indices);
    uint64_t n_cols = b->shape[b->ndim - 1];
    uint64_t b_index[MAX_NDIM];
    uint64_t o_index[MAX_NDIM];

    memcpy(b_index, indices, sizeof(uint64_t) * a->ndim);
    memcpy(o_index, indices, sizeof(uint64_t) * a->ndim);
    for (uint64_t j = 0; j < n_cols; j++){
        b_index[b->ndim - 1] = j;
        o_index[a->ndim] = j;
        if (apply_op("linalg_outer", pa, b_data + tensor_byte_offset(b, b_index),
            a->dtype, b->dtype, promoted, OP_MUL,
            o_data + tensor_byte_offset(outer, o_index), promoted, OPK_BINARY))
            return false;
    }
    return true;
}

/**
 * @brief Vérifie que deux opérandes forment un lot de vecteurs compatible.
 *
 * @param a Premier opérande.
 * @param b Second opérande.
 * @return true si a et b ont au moins 1 dimension, le même nombre de dimensions, les
 * mêmes dimensions de tête, et s'il reste une dimension libre pour le résultat.
 * @note Pose le message d'erreur en cas d'échec.
 */
static bool outer_check(const tensor_t *a, const tensor_t *b)
{
    if (!tensor_usable("linalg_outer", a) || !tensor_usable("linalg_outer", b))
        return false;
    if (a->ndim == 0 || b->ndim == 0){
        set_error("linalg_outer: ndim must be greater or equal to 1");
        return false;
    }
    if (a->ndim != b->ndim
        || memcmp(a->shape, b->shape, sizeof(uint64_t) * (a->ndim - 1)) != 0){
        set_error("linalg_outer: a and b must have the same batch shape");
        return false;
    }
    if (a->ndim == MAX_NDIM){
        set_error("linalg_outer: ndim is equal to MAX_NDIM, no room for the result dimension");
        return false;
    }
    return true;
}

/**
 * @brief Calcule le produit extérieur de a et de b.
 *
 * @param a Tenseur valide de forme (..., m).
 * @param b Tenseur valide de forme (..., n), mêmes dimensions de tête que a.
 * @return Un tenseur de forme (..., m, n) dont l'élément [..., i, j] vaut
 * a[..., i] * b[..., j], au dtype promu de a et b. NULL en cas d'échec.
 * @note Libérer avec tensor_release. Avec des vecteurs (1 dimension) le résultat est
 * la matrice m x n ; avec plus de dimensions, chaque paire de vecteurs du lot
 * donne sa matrice. Pour un dtype entier, un produit qui ne tient pas dans le dtype
 * dépend de apply_op (pas de détection de débordement ici).
 */
tensor_t *linalg_outer(const tensor_t *a, const tensor_t *b)
{
    tensor_t *outer;
    uint64_t shape[MAX_NDIM];
    uint64_t indices[MAX_NDIM] = {0};
    uint64_t numel;
    int promoted;

    if (!outer_check(a, b))
        return NULL;
    promoted = dtype_promote(a->dtype, b->dtype);
    if (promoted < 0){
        set_error("linalg_outer: cannot promote the dtypes of a and b");
        return NULL;
    }
    memcpy(shape, a->shape, sizeof(uint64_t) * a->ndim);
    shape[a->ndim] = b->shape[b->ndim - 1];
    outer = tensor_new(a->ndim + 1, shape, (dtype_t)promoted);
    if (!outer)
        return NULL;
    numel = tensor_numel(a);
    for (uint64_t n = 0; n < numel; n++){
        if (!outer_row(a, b, outer, indices, (dtype_t)promoted)){
            tensor_release(outer);
            return NULL;
        }
        tensor_next_index(a, indices);
    }
    return outer;
}
