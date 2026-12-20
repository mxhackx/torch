/**
 * @file
 * @brief Égalité stricte de deux tenseurs.
 */
#include "main.h"

/**
 * @brief Vérifie que deux tenseurs ont le même dtype, la même shape et les mêmes valeurs.
 *
 * @param a Premier tenseur.
 * @param b Second tenseur.
 * @return true s'ils sont identiques, false sinon ou si un tenseur est invalide.
 * @note Les strides et les offsets peuvent différer. Un NaN n'est égal à rien.
 * @note Une différence de dtype ou de shape n'est pas une erreur.
 */
bool tensor_equal_exact(const tensor_t *a, const tensor_t *b)
{
    uint64_t indices[MAX_NDIM] = {0};
    const char *a_data;
    const char *b_data;
    size_t numel;
    uint8_t po;

    if (!tensor_is_valid("tensor_equal_exact", a) || !tensor_is_valid("tensor_equal_exact", b))
        return false;
    if (a->dtype != b->dtype || a->ndim != b->ndim ||
        memcmp(a->shape, b->shape, a->ndim * sizeof(*a->shape)))
        return false;
    numel = tensor_numel(a);
    a_data = storage_const_data(a->storage);
    b_data = storage_const_data(b->storage);
    for (size_t n = 0; n < numel; n++){
        const char *pa = a_data + tensor_byte_offset(a, indices);
        const char *pb = b_data + tensor_byte_offset(b, indices);
        if (apply_op("tensor_equal_exact", pa, pb, a->dtype, b->dtype, a->dtype, CMP_EQ, &po, DT_BOOL, OPK_CMP))
            return false;
        if (!po)
            return false;
        tensor_next_index(a, indices);
    }
    return true;
}
