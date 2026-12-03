/**
 * @file
 * @brief Opération binaire élément par élément entre deux tenseurs de même shape.
 */
#include "main.h"
#include <math.h>

/**
 * @brief Applique une opération binaire, en entier et en flottant.
 *
 * @param op Opération.
 * @param fns Calculs fournis par l'appelant, ou NULL pour une opération de la liste.
 * @param i Opérandes entiers.
 * @param f Opérandes flottants.
 * @param oi Reçoit le résultat entier.
 * @param of Reçoit le résultat flottant.
 */
static void apply_binary(tensor_op_t op, const binary_fns_t *fns,
    const int64_t *i, const double *f, int64_t *oi, double *of)
{
    if (fns){
        *oi = fns->i(i[0], i[1]);
        *of = fns->f(f[0], f[1]);
        return;
    }
    switch (op){
    #define BINARY_OP(enu, name, op_i, op_f)                      \
    case enu:                                                     \
        { int64_t x = i[0], y = i[1]; (void)x; (void)y; *oi = op_i; } \
        { double x = f[0], y = f[1]; (void)x; (void)y; *of = op_f; }  \
        break;
    #include "binary_op_list.def"
    #undef BINARY_OP
    default:
        break;
    }
}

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
    if (!tensor_is_valid(a) || !tensor_is_valid(b)){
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
    tensor_t *out = NULL;
    const char *a_data = NULL;
    const char *b_data = NULL;
    int64_t i[3] = {0};
    double f[3] = {0};
    bool int_zero_check = false;

    if (!check_binary_args(caller, a, b, op, fns))
        return NULL;
    out = tensor_new(a->ndim, a->shape, a->ndim, dtype_promote(a->dtype, b->dtype));
    if (!out || tensor_numel(out) == 0)
        return out;
    int_zero_check = (op == OP_DIV || op == OP_MOD) && !dtype_is_float(out->dtype);
    a_data = storage_const_data(a->storage);
    b_data = storage_const_data(b->storage);
    for (uint64_t n = 0; n < tensor_numel(out); n++){
        tensor_load_value(a_data + tensor_byte_offset(a, indices), a->dtype, &i[0], &f[0]);
        tensor_load_value(b_data + tensor_byte_offset(b, indices), b->dtype, &i[1], &f[1]);
        if (int_zero_check && i[1] == 0){
            set_error("%s: integer division by zero", caller);
            tensor_release(out);
            return NULL;
        }
        apply_binary(op, fns, i, f, &i[2], &f[2]);
        tensor_store_value((char *)storage_data(out->storage) + n * dtype_size(out->dtype), out->dtype, i[2], f[2]);
        tensor_next_index(out, indices);
    }
    return out;
}
