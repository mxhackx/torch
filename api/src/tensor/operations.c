/**
 * @file
 * @brief Opérations binaires élément par élément, générées depuis binary_op_list.def.
 */
#include "main.h"

/**
 * @brief Génère tensor_add, tensor_sub, tensor_mul, tensor_div, tensor_mod et tensor_pow.
 *
 * @param enu Constante de tensor_op_t.
 * @param name Nom de l'opération : la fonction générée est tensor_<name>(a, b).
 * @param op_i Calcul sur les entiers (non utilisé ici).
 * @param op_f Calcul sur les flottants (non utilisé ici).
 * @return La fonction générée retourne un nouveau tenseur contigu, ou NULL en cas d'échec.
 * @note a et b doivent avoir la même shape (pas de diffusion). Le résultat
 * prend le dtype promu : int32 + float32 donne float32.
 * @note Un bool + bool vaut 1 si l'un des deux est vrai. Une opération entière
 * qui déborde revient à zéro (modulo 2^64).
 * @note Une division ou un modulo entier par zéro est une erreur ; en flottant
 * le résultat est inf ou NaN. Un exposant entier négatif donne 0, sauf pour
 * une base de 1 ou de -1.
 */
#define BINARY_OP(enu, name, op_i, op_f)                            \
tensor_t *tensor_##name(const tensor_t *a, const tensor_t *b)       \
{                                                                   \
    return tensor_elementwise("tensor_" #name, a, b, enu, NULL);    \
}
#include "binary_op_list.def"
#undef BINARY_OP
