/**
 * @file
 * @brief Opération unaire élément par élément sur un tenseur.
 */
#include "main.h"
#include <math.h>

/** @brief Le résultat garde le dtype de l'entrée. */
#define OUT_SAME(d) (d)
/** @brief Un entier ou un bool donne un float32, un flottant est conservé. */
#define OUT_FLOAT(d) (dtype_is_float(d) ? (d) : DT_FLOAT32)

/**
 * @brief Donne le dtype du résultat d'une opération unaire.
 *
 * @param op Opération.
 * @param dtype Dtype de l'entrée.
 * @return Le dtype du résultat (celui de l'entrée pour une opération personnalisée).
 */
static dtype_t unary_out_dtype(tensor_unary_op_t op, dtype_t dtype)
{
    switch (op){
    #define UNARY_OP(enu, name, op_i, op_f, out) case enu: return OUT_##out(dtype);
    #include "unary_op_list.def"
    #undef UNARY_OP
    default:
        return dtype;
    }
}

/**
 * @brief Applique une opération unaire, en entier et en flottant.
 *
 * @param op Opération.
 * @param fns Calculs fournis par l'appelant, ou NULL pour une opération de la liste.
 * @param xi Opérande entier.
 * @param xf Opérande flottant.
 * @param oi Reçoit le résultat entier.
 * @param of Reçoit le résultat flottant.
 */
static void apply_unary(tensor_unary_op_t op, const unary_fns_t *fns,
    int64_t xi, double xf, int64_t *oi, double *of)
{
    if (fns){
        *oi = fns->i(xi);
        *of = fns->f(xf);
        return;
    }
    switch (op){
    #define UNARY_OP(enu, name, op_i, op_f, out)                  \
    case enu:                                                     \
        { int64_t x = xi; (void)x; *oi = op_i; }                  \
        { double x = xf; (void)x; *of = op_f; }                   \
        break;
    #include "unary_op_list.def"
    #undef UNARY_OP
    default:
        break;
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
    tensor_unary_op_t op, const unary_fns_t *fns)
{
    if (!tensor_is_valid(tensor)){
        set_error("%s: tensor is not valid", caller);
        return false;
    }
    if ((int)op < 0 || op >= UOP_COUNT || (op == UOP_CUSTOM_UNARY) != (fns != NULL)){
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
    tensor_unary_op_t op, const unary_fns_t *fns)
{
    uint64_t indices[MAX_NDIM] = {0};
    tensor_t *out = NULL;
    const char *data = NULL;
    int64_t i[2] = {0};
    double f[2] = {0};

    if (!check_unary_args(caller, tensor, op, fns))
        return NULL;
    out = tensor_new(tensor->ndim, tensor->shape, tensor->ndim,
        unary_out_dtype(op, tensor->dtype));
    if (!out || tensor_numel(out) == 0)
        return out;
    data = storage_const_data(tensor->storage);
    for (uint64_t n = 0; n < tensor_numel(out); n++){
        tensor_load_value(data + tensor_byte_offset(tensor, indices), tensor->dtype, &i[0], &f[0]);
        apply_unary(op, fns, i[0], f[0], &i[1], &f[1]);
        tensor_store_value((char *)storage_data(out->storage) + n * dtype_size(out->dtype), out->dtype, i[1], f[1]);
        tensor_next_index(out, indices);
    }
    return out;
}
