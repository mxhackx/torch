/**
 * @file
 * @brief Opération binaire élément par élément entre un tenseur et un scalaire.
 */
#include "main.h"

/**
 * @brief Combine un tenseur et un scalaire, élément par élément, dans un nouveau tenseur.
 *
 * @param caller Nom de la fonction appelante, pour le message d'erreur.
 * @param a Tenseur.
 * @param value Adresse du scalaire, lu avec dtype_value.
 * @param dtype_value Dtype du scalaire.
 * @param op Opération à appliquer.
 * @param fns Calculs de l'appelant (obligatoires pour OP_CUSTOM_BINARY, NULL sinon).
 * @param rop false pour « tenseur op scalaire », true pour « scalaire op tenseur ».
 * @return Le résultat, contigu, de la shape de a, ou NULL en cas d'échec.
 * @note Le résultat prend le dtype promu (dtype_promote) du tenseur et du scalaire.
 * @note Une division ou un modulo entier par zéro est une erreur ; en
 * flottant, le résultat est inf ou NaN.
 */
tensor_t *tensor_scalar(const char *caller, const tensor_t *a, const void *value, dtype_t dtype_value, tensor_op_t op, const binary_fns_t *fns, bool rop)
{
    uint64_t indices[MAX_NDIM] = {0};
    tensor_t *out;
    const char *a_data;
    char *out_data;
    bool int_zero_check;
    dtype_t promoted;
    size_t promoted_size;
    size_t numel;
    int promoted_kind;
    int64_t vi = 0;
    double vf = 0;
    double vpaf = 0;
    int64_t vpai = 0;

    if (!check_scalar_args(caller, a, value, dtype_value, op, fns))
        return NULL;
    promoted = dtype_promote(a->dtype, dtype_value);
    out = tensor_new(a->ndim, a->shape, a->ndim, promoted);
    if (!out)
        return NULL;
    numel = tensor_numel(out);
    if (numel == 0)
        return out;
    int_zero_check = (op == OP_DIV || op == OP_MOD) && !dtype_is_float(out->dtype);
    promoted_kind = dtype_kind(promoted);
    if (promoted_kind == KIND_FLOAT)
        vf = READ_AS(double, value, dtype_value);
    else
        vi = READ_AS(int64_t, value, dtype_value);
    if (int_zero_check && !rop && vi == 0){
        set_error("%s: integer division by zero", caller);
        tensor_release(out);
        return NULL;
    }
    a_data = storage_const_data(a->storage);
    out_data = storage_data(out->storage);
    promoted_size = dtype_size(promoted);
    for (uint64_t n = 0; n < numel; n++){
        const char *pa = a_data + tensor_byte_offset(a, indices);
        char *po = out_data + n * promoted_size;

        if (promoted_kind == KIND_FLOAT)
            vpaf = READ_AS(double, pa, a->dtype);
        else
            vpai = READ_AS(int64_t, pa, a->dtype);
        if (int_zero_check && rop && vpai == 0){
            set_error("%s: integer division by zero", caller);
            tensor_release(out);
            return NULL;
        }
        if (fns){
            if (promoted_kind == KIND_FLOAT)
                vpaf = fns->f(rop ? vf : vpaf, rop ? vpaf : vf);
            else
                vpai = fns->i(rop ? vi : vpai, rop ? vpai : vi);
            tensor_store_value(po, promoted, vpai, vpaf);
        }
        else
            apply_scalar_op(caller, rop ? vi : vpai, rop ? vf : vpaf, rop ? vpai : vi, rop ? vpaf : vf, promoted, op, po, promoted, OPK_BINARY);
        tensor_next_index(out, indices);
    }
    return out;
}
