/**
 * @file
 * @brief Opérations élément par élément dont les calculs sont fournis par l'appelant.
 */
#include "main.h"

/**
 * @brief Combine deux tenseurs avec des fonctions fournies par l'appelant.
 *
 * @param a Premier opérande.
 * @param b Second opérande.
 * @param fns fns->i calcule les éléments entiers (bool, uint8, int32, int64),
 * fns->f les éléments flottants.
 * @return Un nouveau tenseur contigu, ou NULL en cas d'échec.
 * @note Mêmes règles que tensor_add : même shape, dtype promu. fns->i reçoit
 * les valeurs en int64_t, fns->f en double ; le résultat est converti au dtype
 * promu.
 */
tensor_t *tensor_custom_binary_op(const tensor_t *a, const tensor_t *b,
    const binary_fns_t *fns)
{
    return tensor_elementwise("tensor_custom_binary_op", a, b,
        OP_CUSTOM_BINARY, fns);
}

/**
 * @brief Applique des fonctions fournies par l'appelant à chaque élément.
 *
 * @param tensor Opérande.
 * @param fns fns->i calcule les éléments entiers, fns->f les flottants.
 * @return Un nouveau tenseur contigu de même dtype, ou NULL en cas d'échec.
 */
tensor_t *tensor_custom_unary_op(const tensor_t *tensor,
    const unary_fns_t *fns)
{
    return tensor_unary("tensor_custom_unary_op", tensor, UOP_CUSTOM_UNARY,
        fns);
}
