/**
 * @file
 * @brief Matrice de Vandermonde : les puissances successives de chaque valeur d'un vecteur.
 */
#include "main.h"

/**
 * @brief Écrit une ligne de puissances : v^e pour chaque colonne.
 *
 * @param v Tenseur source.
 * @param vander Tenseur résultat, créé avec une dimension de plus.
 * @param indices Indice de l'élément courant de v (ndim valeurs).
 * @param increasing true pour les puissances 0, 1, ..., n_cols - 1 ; false pour
 * n_cols - 1, ..., 0.
 * @return true si toutes les colonnes ont été écrites, false si apply_op a échoué.
 * @note L'exposant est calculé pour la colonne col : col si increasing, sinon
 * n_cols - 1 - col.
 */
static bool vander_row(const tensor_t *v, tensor_t *vander, const uint64_t *indices,
    bool increasing)
{
    const char *src = storage_const_data(v->storage);
    char *dst = storage_data(vander->storage);
    uint64_t out[MAX_NDIM];
    uint64_t n_cols = vander->shape[v->ndim];
    int64_t exponent;

    memcpy(out, indices, sizeof(uint64_t) * v->ndim);
    for (uint64_t col = 0; col < n_cols; col++){
        out[v->ndim] = col;
        exponent = (int64_t)(increasing ? col : n_cols - 1 - col);
        if (apply_op("linalg_vander", src + tensor_byte_offset(v, indices), &exponent,
            v->dtype, DT_INT64, v->dtype, OP_POW,
            dst + tensor_byte_offset(vander, out), v->dtype, OPK_BINARY))
            return false;
    }
    return true;
}

/**
 * @brief Construit la matrice de Vandermonde d'un vecteur, ou d'un lot de vecteurs.
 *
 * @param v Tenseur valide d'au moins 1 dimension, de forme (..., n).
 * @param n_cols Nombre de colonnes, donc de puissances (degré + 1). 0 donne un
 * résultat sans colonne.
 * @param increasing true : colonnes v^0, v^1, ..., v^(n_cols-1). false : v^(n_cols-1),
 * ..., v^1, v^0 (ordre de numpy.vander).
 * @return Un tenseur de forme (..., n, n_cols) et de même dtype que v, NULL en cas d'échec.
 * @note Libérer avec tensor_release. Pour un dtype entier, un résultat qui ne tient pas
 * dans le dtype dépend de apply_op (pas de détection de débordement ici).
 */
tensor_t *linalg_vander(const tensor_t *v, uint64_t n_cols, bool increasing)
{
    tensor_t *vander;
    uint64_t shape[MAX_NDIM];
    uint64_t indices[MAX_NDIM] = {0};
    uint64_t numel;

    if (!tensor_usable("linalg_vander", v))
        return NULL;
    if (v->ndim == 0){
        set_error("linalg_vander: ndim must be greater or equal to 1");
        return NULL;
    }
    if (v->ndim == MAX_NDIM){
        set_error("linalg_vander: ndim is equal to MAX_NDIM, no room for the column dimension");
        return NULL;
    }
    memcpy(shape, v->shape, sizeof(uint64_t) * v->ndim);
    shape[v->ndim] = n_cols;
    vander = tensor_new(v->ndim + 1, shape, v->dtype);
    if (!vander)
        return NULL;
    numel = tensor_numel(v);
    for (uint64_t n = 0; n < numel; n++){
        if (!vander_row(v, vander, indices, increasing)){
            tensor_release(vander);
            return NULL;
        }
        tensor_next_index(v, indices);
    }
    return vander;
}
