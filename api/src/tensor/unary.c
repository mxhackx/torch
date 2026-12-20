/**
 * @file
 * @brief Opération unaire élément par élément sur un tenseur.
 */
#include "main.h"

/** @brief Un entier ou un bool donne un float32, un flottant est conservé. */
#define OUT_FLOAT(d) (dtype_is_float(d) ? (d) : DT_FLOAT32)

/**
 * @brief Donne le dtype du résultat d'une opération unaire.
 *
 * @param op Opération.
 * @param dtype Dtype de l'entrée.
 * @return Le dtype du résultat (celui de l'entrée pour une opération personnalisée).
 */
static dtype_t unary_out_dtype(tensor_op_t op, dtype_t dtype)
{
    switch (op){
    case UOP_LOG: case UOP_EXP: case UOP_SQRT:
        return OUT_FLOAT(dtype);
    default:
        return dtype;
    }
}

/**
 * @brief Vérifie qu'un tenseur et une opération unaire sont valides.
 *
 * @param caller Nom de la fonction appelante, pour le message d'erreur.
 * @param tensor Tenseur.
 * @param op Opération.
 * @param fns Calculs fournis par l'appelant, ou NULL.
 * @return true si tout est valide, false sinon.
 */
static bool check_unary_args(const char *caller, const tensor_t *tensor,
    tensor_op_t op, const unary_fns_t *fns)
{
    if (!tensor_is_valid(caller, tensor))
        return false;
    if ((int)op < 0 || op_kind(op) != OPK_UNARY || (op == UOP_CUSTOM_UNARY) != (fns != NULL)){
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
 * @brief Applique une opération à chaque élément d'un tenseur, dans un nouveau tenseur.
 *
 * @param caller Nom de la fonction appelante, pour le message d'erreur.
 * @param tensor Tenseur d'entrée.
 * @param op Opération à appliquer.
 * @param fns Calculs de l'appelant (obligatoires pour UOP_CUSTOM_UNARY, NULL sinon).
 * @return Le résultat, contigu, ou NULL en cas d'échec.
 * @note Le dtype du résultat dépend de l'opération : neg et abs gardent le
 * dtype, log, exp et sqrt donnent un float32 pour un entier ou un bool.
 * @note log(0) vaut -inf, log et sqrt d'un négatif valent NaN, comme PyTorch.
 */
tensor_t *tensor_unary(const char *caller, const tensor_t *tensor,
    tensor_op_t op, const unary_fns_t *fns)
{
    uint64_t indices[MAX_NDIM] = {0};
    tensor_t *out = NULL;
    const char *data = NULL;
    char *out_data;
    dtype_t promoted;

    if (!check_unary_args(caller, tensor, op, fns))
        return NULL;
    promoted = unary_out_dtype(op, tensor->dtype);
    out = tensor_new(tensor->ndim, tensor->shape, tensor->ndim, promoted);
    if (!out || tensor_numel(out) == 0)
        return out;
    data = storage_const_data(tensor->storage);
    out_data = storage_data(out->storage);
    for (uint64_t n = 0; n < tensor_numel(out); n++){
        const char *pa = data + tensor_byte_offset(tensor, indices);
        char *po = out_data + tensor_byte_offset(out, indices);

        if (fns){
            int64_t xi = READ_AS(int64_t, pa, tensor->dtype);
            double xf = READ_AS(double, pa, tensor->dtype);
            tensor_store_value(po, promoted, fns->i(xi), fns->f(xf));
        } else
            apply_op(caller, pa, NULL, tensor->dtype, tensor->dtype, promoted, op, po, promoted, OPK_UNARY);
        tensor_next_index(out, indices);
    }
    return out;
}
