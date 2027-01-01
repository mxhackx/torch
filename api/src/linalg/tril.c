/**
 * @file
 * @brief Parties triangulaire inférieure (tril) et supérieure (triu) d'une matrice.
 */
#include "main.h"

/**
 * @brief Dit si l'élément (i, j) est sur la diagonale k ou en dessous.
 *
 * @param i Ligne.
 * @param j Colonne.
 * @param k Décalage de la diagonale (positif : au-dessus, négatif : en dessous).
 * @return true si j - i <= k.
 * @note Comparaison sans débordement, même pour k = INT64_MIN ou INT64_MAX.
 */
static bool tri_below(uint64_t i, uint64_t j, int64_t k)
{
    uint64_t neg_k = 0 - (uint64_t)k;

    if (j >= i)
        return k >= 0 && j - i <= (uint64_t)k;
    return k >= 0 || i - j >= neg_k;
}

/**
 * @brief Dit si l'élément (i, j) est sur la diagonale k ou au-dessus.
 *
 * @param i Ligne.
 * @param j Colonne.
 * @param k Décalage de la diagonale (positif : au-dessus, négatif : en dessous).
 * @return true si j - i >= k.
 * @note Comparaison sans débordement, même pour k = INT64_MIN ou INT64_MAX.
 */
static bool tri_above(uint64_t i, uint64_t j, int64_t k)
{
    uint64_t neg_k = 0 - (uint64_t)k;

    if (j >= i)
        return k <= 0 || j - i >= (uint64_t)k;
    return k <= 0 && i - j <= neg_k;
}

/**
 * @brief Copie les éléments gardés des matrices formées par les deux dernières
 * dimensions, les autres restent à zéro.
 *
 * @param caller Nom de la fonction publique, pour les messages d'erreur.
 * @param tensor Tenseur d'au moins 2 dimensions.
 * @param k Décalage de la diagonale.
 * @param lower true pour garder le bas (tril), false pour garder le haut (triu).
 * @return Un nouveau tenseur de même forme et de même dtype, NULL en cas d'échec.
 */
static tensor_t *tri_build(const char *caller, const tensor_t *tensor, int64_t k, bool lower)
{
    tensor_t *out;
    const void *src;
    void *dst;
    uint64_t indices[MAX_NDIM] = {0};
    uint64_t numel;
    size_t dsize;
    uint64_t i;
    uint64_t j;
    bool keep;

    if (!tensor_usable(caller, tensor))
        return NULL;
    if (tensor->ndim < 2){
        set_error("%s: ndim must be greater or equal to 2", caller);
        return NULL;
    }
    out = tensor_zeros(tensor->ndim, tensor->shape, tensor->dtype);
    if (!out)
        return NULL;
    numel = tensor_numel(tensor);
    dsize = dtype_size(tensor->dtype);
    src = storage_const_data(tensor->storage);
    dst = storage_data(out->storage);
    for (uint64_t n = 0; n < numel; n++){
        i = indices[tensor->ndim - 2];
        j = indices[tensor->ndim - 1];
        keep = lower ? tri_below(i, j, k) : tri_above(i, j, k);
        if (keep)
            memmove((char *)dst + tensor_byte_offset(out, indices),
                (const char *)src + tensor_byte_offset(tensor, indices), dsize);
        tensor_next_index(tensor, indices);
    }
    return out;
}

/**
 * @brief Garde la partie triangulaire inférieure des matrices formées par les
 * deux dernières dimensions.
 *
 * @param tensor Tenseur valide d'au moins 2 dimensions.
 * @param k Décalage de la diagonale : 0 pour la principale, positif au-dessus,
 * négatif en dessous. Les éléments de la diagonale k et en dessous sont gardés.
 * @return Un nouveau tenseur de même forme et de même dtype, avec des zéros
 * au-dessus de la diagonale k. NULL en cas d'échec.
 * @note Libérer avec tensor_release.
 */
tensor_t *linalg_tril(const tensor_t *tensor, int64_t k)
{
    return tri_build("linalg_tril", tensor, k, true);
}

/**
 * @brief Garde la partie triangulaire supérieure des matrices formées par les
 * deux dernières dimensions.
 *
 * @param tensor Tenseur valide d'au moins 2 dimensions.
 * @param k Décalage de la diagonale : 0 pour la principale, positif au-dessus,
 * négatif en dessous. Les éléments de la diagonale k et au-dessus sont gardés.
 * @return Un nouveau tenseur de même forme et de même dtype, avec des zéros
 * sous la diagonale k. NULL en cas d'échec.
 * @note Libérer avec tensor_release.
 */
tensor_t *linalg_triu(const tensor_t *tensor, int64_t k)
{
    return tri_build("linalg_triu", tensor, k, false);
}
