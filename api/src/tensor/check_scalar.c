/**
 * @file
 * @brief Vérification des arguments d'une opération tenseur-scalaire.
 */
#include "main.h"

/**
 * @brief Vérifie que le tenseur, le scalaire et l'opération peuvent être combinés.
 *
 * @param caller Nom de la fonction appelante, pour le message d'erreur.
 * @param tensor Tenseur.
 * @param value Adresse du scalaire.
 * @param value_dtype Dtype du scalaire.
 * @param op Opération.
 * @param fns Calculs fournis par l'appelant, ou NULL.
 * @return true si tout est valide, false sinon.
 */
bool check_scalar_args(const char *caller, const tensor_t *tensor,
    const void *value, dtype_t value_dtype, tensor_op_t op, const binary_fns_t *fns)
{
    if (!tensor_is_valid(caller, tensor))
        return false;
    if (!value){
        set_error("%s: value is NULL", caller);
        return false;
    }
    if (!dtype_is_valid(caller, value_dtype))
        return false;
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
