/**
 * @file
 * @brief Opérations tenseur-scalaire, générées depuis binary_op_list.def.
 */
#include "main.h"

/**
 * @brief Génère tensor_add_scalar, tensor_sub_scalar, tensor_mul_scalar,
 * tensor_div_scalar, tensor_mod_scalar et tensor_pow_scalar.
 *
 * @param enu Constante de tensor_op_t.
 * @param name Nom de l'opération : la fonction générée est
 * tensor_<name>_scalar(tensor, value, dtype).
 * @param op_i Calcul sur les entiers (non utilisé ici).
 * @param op_f Calcul sur les flottants (non utilisé ici).
 * @return La fonction générée retourne un nouveau tenseur contigu, ou NULL en cas d'échec.
 * @note Le calcul se fait « tenseur op nombre ». value pointe sur un nombre du
 * dtype donné (au moins dtype_size(dtype) octets lisibles). Le résultat prend
 * le dtype promu : int32 avec un int32 reste int32, int32 avec un float64 donne
 * float64.
 * @note Une division ou un modulo entier par zéro est une erreur.
 */
#define BINARY_OP(enu, name, op_i, op_f)                                        \
tensor_t *tensor_##name##_scalar(const tensor_t *tensor, const void *value,     \
    dtype_t dtype)                                                              \
{                                                                               \
    return tensor_scalar("tensor_" #name "_scalar", tensor, value, dtype, enu,  \
        NULL, false);                                                           \
}
#include "binary_op_list.def"
#undef BINARY_OP
