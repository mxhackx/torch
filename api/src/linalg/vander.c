/**
 * @file
 * @brief Matrice de Vandermonde : les puissances successives de chaque valeur d'un vecteur.
 */
#include "main.h"

/**
 * @brief Donne la colonne qui reçoit la puissance e.
 *
 * @param e Exposant, de 0 à n_cols - 1.
 * @param n_cols Nombre de colonnes.
 * @param increasing true si les puissances croissent avec la colonne.
 * @return e si increasing, sinon n_cols - 1 - e.
 */
static uint64_t vander_column(uint64_t e, uint64_t n_cols, bool increasing)
{
    return increasing ? e : n_cols - 1 - e;
}

/**
 * @brief Écrit une ligne de puissances par multiplications successives.
 *
 * @param v Tenseur source.
 * @param vander Tenseur résultat, créé avec une dimension de plus.
 * @param indices Indice de l'élément courant de v (ndim valeurs).
 * @param increasing true pour les puissances 0, 1, ..., n_cols - 1 de gauche à droite ;
 * false pour l'ordre inverse.
 * @return true si toutes les colonnes ont été écrites, false si apply_op a échoué.
 * @note La puissance 0 vaut 1 (x^0, calculé par OP_POW) ; chaque puissance e suivante est
 * la précédente multipliée par x (OP_MUL), comme numpy.vander. Les calculs se font
 * toujours dans l'ordre croissant des exposants, seule la colonne d'écriture change.
 */
static bool vander_row(const tensor_t *v, tensor_t *vander, const uint64_t *indices,
    bool increasing)
{
    const char *x = (const char *)storage_const_data(v->storage) + tensor_byte_offset(v, indices);
    char *dst = storage_data(vander->storage);
    uint64_t out[MAX_NDIM];
    uint64_t n_cols = vander->shape[v->ndim];
    int64_t zero = 0;
    const char *prev = NULL;
    char *cur;

    memcpy(out, indices, sizeof(uint64_t) * v->ndim);
    for (uint64_t e = 0; e < n_cols; e++){
        out[v->ndim] = vander_column(e, n_cols, increasing);
        cur = dst + tensor_byte_offset(vander, out);
        if (e == 0 && apply_op("linalg_vander", x, &zero, v->dtype, DT_INT64, v->dtype,
            OP_POW, cur, v->dtype, OPK_BINARY))
            return false;
        if (e > 0 && apply_op("linalg_vander", prev, x, v->dtype, v->dtype, v->dtype,
            OP_MUL, cur, v->dtype, OPK_BINARY))
            return false;
        prev = cur;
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
