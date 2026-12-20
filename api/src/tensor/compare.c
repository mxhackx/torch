/**
 * @file
 * @brief Comparaisons élément par élément, générées depuis compare_list.def.
 */
#include "main.h"

/**
 * @brief Vérifie que les deux tenseurs sont valides et de même shape.
 *
 * @param caller Nom de la fonction publique, cité dans le message d'erreur.
 * @param a Premier tenseur.
 * @param b Second tenseur.
 * @return true si la comparaison est possible, false sinon.
 */
static bool check_compare(const char *caller, const tensor_t *a, const tensor_t *b)
{
    if (!tensor_is_valid(caller, a) || !tensor_is_valid(caller, b)){
        set_error("%s: a or b is not valid", caller);
        return false;
    }
    if (a->ndim != b->ndim || memcmp(a->shape, b->shape, a->ndim * sizeof(*a->shape))){
        set_error("%s: shape mismatch (ndim %u and %u, or different sizes)", caller, a->ndim, b->ndim);
        return false;
    }
    return true;
}

/**
 * @brief Moteur des comparaisons élément par élément.
 *
 * @param caller Nom de la fonction publique, cité dans le message d'erreur.
 * @param a Premier tenseur.
 * @param b Second tenseur, de même shape.
 * @param op Comparaison à appliquer.
 * @return Un nouveau tenseur bool contigu, ou NULL en cas d'échec.
 */
tensor_t *tensor_compare(const char *caller, const tensor_t *a, const tensor_t *b, tensor_op_t op)
{
    tensor_t *tensor;
    const char *a_data;
    const char *b_data;
    size_t numel;
    uint64_t indices_a[MAX_NDIM] = {0}, indices_b[MAX_NDIM] = {0};
    void *tensor_data;
    size_t bool_size;
    int promoted;

    if (!check_compare(caller, a, b))
        return NULL;
    tensor = tensor_new(a->ndim, a->shape, a->ndim, DT_BOOL);
    if (!tensor)
        return NULL;
    numel  = tensor_numel(tensor);
    if (numel == 0)
        return tensor;
    a_data = storage_const_data(a->storage);
    b_data = storage_const_data(b->storage);
    tensor_data = storage_data(tensor->storage);
    bool_size = dtype_size(tensor->dtype);
    promoted = dtype_promote(a->dtype, b->dtype);
    for (uint64_t n = 0; n < numel; n++){
        size_t byte_offset_a = tensor_byte_offset(a, indices_a);
        size_t byte_offset_b = tensor_byte_offset(b, indices_b);
        apply_op(caller, a_data + byte_offset_a, b_data + byte_offset_b, a->dtype, b->dtype, promoted, op, (char *)tensor_data + (tensor->offset + n) * bool_size, DT_BOOL, OPK_CMP);
        tensor_next_index(a, indices_a);
        tensor_next_index(b, indices_b);
    }
    return tensor;
}

/**
 * @brief Génère tensor_equal, tensor_not_equal, tensor_greater, tensor_less,
 * tensor_greater_equal et tensor_less_equal.
 *
 * @param enu Constante de tensor_op_t.
 * @param name Nom : la fonction générée est tensor_<name>(a, b).
 * @param expr Expression de comparaison (non utilisée ici).
 * @return La fonction générée retourne un nouveau tenseur bool, ou NULL en cas d'échec.
 * @note a et b doivent avoir la même shape. Les dtypes peuvent différer.
 * @note Avec un NaN, seul tensor_not_equal vaut vrai.
 */
#define COMPARE_OP(enu, name, expr)                                 \
tensor_t *tensor_##name(const tensor_t *a, const tensor_t *b)       \
{                                                                   \
    return tensor_compare("tensor_" #name, a, b, enu);              \
}
#include "compare_list.def"
#undef COMPARE_OP
