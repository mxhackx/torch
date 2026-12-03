/**
 * @file
 * @brief Opérations unaires élément par élément, générées depuis unary_op_list.def.
 */
#include "main.h"

/**
 * @brief Génère tensor_neg, tensor_abs, tensor_log, tensor_exp et tensor_sqrt.
 *
 * @param enu Constante de tensor_unary_op_t.
 * @param name Nom de l'opération : la fonction générée est tensor_<name>(tensor).
 * @param op_i Calcul sur les entiers (non utilisé ici).
 * @param op_f Calcul sur les flottants (non utilisé ici).
 * @param out Dtype du résultat (non utilisé ici).
 * @return La fonction générée retourne un nouveau tenseur contigu, ou NULL en cas d'échec.
 * @note neg et abs gardent le dtype ; log, exp et sqrt donnent un float32 pour
 * un entier ou un bool. log(0) vaut -inf, log et sqrt d'un négatif valent NaN.
 * @note abs(INT64_MIN) vaut INT64_MIN ; neg sur un bool ne change rien.
 */
#define UNARY_OP(enu, name, op_i, op_f, out)                        \
tensor_t *tensor_##name(const tensor_t *tensor)                     \
{                                                                   \
    return tensor_unary("tensor_" #name, tensor, enu, NULL);        \
}
#include "unary_op_list.def"
#undef UNARY_OP
