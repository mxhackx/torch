/**
 * @file
 * @brief Opération binaire élément par élément entre deux tenseurs de même shape.
 */
#include "main.h"

/**
 * @brief Vérifie que deux tenseurs et une opération peuvent être combinés.
 *
 * @param caller Nom de la fonction appelante, pour le message d'erreur.
 * @param a Premier tenseur.
 * @param b Second tenseur.
 * @param op Opération.
 * @param fns Calculs fournis par l'appelant, ou NULL.
 * @return true si tout est valide, false sinon.
 */
static bool check_binary_args(const char *caller, const tensor_t *a,
    const tensor_t *b, tensor_op_t op, const binary_fns_t *fns)
{
    if (!tensor_is_valid(caller, a) || !tensor_is_valid(caller, b)){
        set_error("%s: a or b is not valid", caller);
        return false;
    }
    if (a->ndim != b->ndim || memcmp(a->shape, b->shape, a->ndim * sizeof(*a->shape))){
        set_error("%s: shape mismatch (ndim %u and %u, or different sizes)", caller, a->ndim, b->ndim);
        return false;
    }
    if ((int)op < 0 || op >= OP_COUNT || (op == OP_CUSTOM_BINARY) != (fns != NULL)){
        set_error("%s: invalid operation %d (custom functions are required "
            "for, and only for, a custom operation)", caller, (int)op);
        return false;
    }
    if (fns && (!fns->i || !fns->f)){
        set_error("%s: fns->i and fns->f must not be NULL", caller);
        return false;
    }
    return true;
}

/**
 * @brief Combine deux tenseurs élément par élément dans un nouveau tenseur.
 *
 * @param caller Nom de la fonction appelante, pour le message d'erreur.
 * @param a Premier opérande.
 * @param b Second opérande.
 * @param op Opération à appliquer.
 * @param fns Calculs de l'appelant (obligatoires pour OP_CUSTOM_BINARY, NULL sinon).
 * @return Le résultat, contigu, ou NULL en cas d'échec.
 * @note Les deux tenseurs doivent avoir la même shape ; leurs strides et leurs
 * dtypes peuvent différer. Le résultat prend le dtype promu (dtype_promote).
 * @note Une division ou un modulo entier par zéro est une erreur ; en
 * flottant, le résultat est inf ou NaN.
 */
tensor_t *tensor_elementwise(const char *caller, const tensor_t *a, const tensor_t *b, tensor_op_t op, const binary_fns_t *fns)
{
    uint64_t indices[MAX_NDIM] = {0};
    tensor_t *out;
    const char *a_data;
    const char *b_data;
    char *out_data;
    bool int_zero_check;
    dtype_t promoted;
    size_t promoted_size;
    size_t numel;

    if (!check_binary_args(caller, a, b, op, fns))
        return NULL;
    promoted = dtype_promote(a->dtype, b->dtype);
    out = tensor_new(a->ndim, a->shape, a->ndim, promoted);
    numel = tensor_numel(out);
    if (!out || numel == 0)
        return out;
    int_zero_check = (op == OP_DIV || op == OP_MOD) && !dtype_is_float(out->dtype);
    a_data = storage_const_data(a->storage);
    b_data = storage_const_data(b->storage);
    out_data = storage_data(out->storage);
    promoted_size = dtype_size(promoted);
    for (uint64_t n = 0; n < numel; n++){
        const char *pa = a_data + tensor_byte_offset(a, indices);
        const char *pb = b_data + tensor_byte_offset(b, indices);
        char *po = out_data + n * promoted_size;
        if (int_zero_check && READ_AS(int64_t, pb, b->dtype) == 0){
            set_error("%s: integer division by zero", caller);
            tensor_release(out);
            return NULL;
        }
        if (fns){
            if (dtype_kind(promoted) == KIND_FLOAT){
                double f = fns->f(READ_AS(double, pa, a->dtype), READ_AS(double, pb, b->dtype));
                tensor_store_value(po, promoted, 0, f);
            }
            else {
                int64_t i = fns->i(READ_AS(int64_t, pa, a->dtype), READ_AS(int64_t, pb, b->dtype));
                tensor_store_value(po, promoted, i, 0);
            }
        }
        else
            apply_op(caller, pa, pb, a->dtype, b->dtype, promoted, op, po, promoted, OPK_BINARY);
        tensor_next_index(out, indices);
    }
    return out;
}
