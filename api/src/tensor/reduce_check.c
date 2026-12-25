/**
 * @file
 * @brief Contrôles d'une réduction : dtype du résultat et arguments.
 */
#include "main.h"

/**
 * @brief Choisit le dtype du résultat d'une réduction.
 *
 * @param dtype Type de l'entrée.
 * @param op Réduction.
 * @return bool pour any et all, int64 pour les positions et pour les sommes et
 * produits d'entiers ; sinon le type d'entrée.
 */
dtype_t reduce_dtype(dtype_t dtype, tensor_reduce_t op)
{
    if (op == REDUCE_ANY || op == REDUCE_ALL)
        return DT_BOOL;
    if (op == REDUCE_ARGMAX || op == REDUCE_ARGMIN || op == REDUCE_EQUAL || op == REDUCE_LESS || op == REDUCE_GREATER || op == REDUCE_NE)
        return DT_INT64;
    if ((op == REDUCE_SUM || op == REDUCE_PROD) && !dtype_is_float(dtype))
        return DT_INT64;
    return dtype;
}

/**
 * @brief Vérifie les arguments et normalise l'axe.
 *
 * @param caller Nom de la fonction publique.
 * @param tensor Tenseur.
 * @param axis Axe, négatif depuis la fin ; reçoit l'axe positif.
 * @param op Réduction.
 * @return true si la réduction est possible.
 */
bool check_reduce(const char *caller, const tensor_t *tensor, int *axis,
    tensor_reduce_t op)
{
    if (!tensor_usable(caller, tensor))
        return false;
    if ((int)op < 0 || op >= REDUCE_COUNT){
        set_error("%s: invalid reduction %d", caller, (int)op);
        return false;
    }
    if (*axis < -tensor->ndim || *axis >= tensor->ndim){
        set_error("%s: axis %d out of range for %u dims", caller, *axis, tensor->ndim);
        return false;
    }
    if (*axis < 0)
        *axis += tensor->ndim;
    if (op == REDUCE_MEAN && !dtype_is_float(tensor->dtype)){
        set_error("%s: dtype %s is not a float, use tensor_cast first", caller,
            dtype_name(tensor->dtype));
        return false;
    }
    if (IS_PICK(op) && !tensor->shape[*axis]){
        set_error("%s: axis %d is empty", caller, *axis);
        return false;
    }
    return true;
}
