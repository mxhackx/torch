/**
 * @file
 * @brief Opérations binaires avec diffusion, générées depuis binary_op_list.def.
 */
#include "main.h"

/**
 * @brief Génère tensor_add_broadcast, tensor_sub_broadcast, tensor_mul_broadcast,
 * tensor_div_broadcast, tensor_mod_broadcast et tensor_pow_broadcast.
 *
 * @param enu Constante de tensor_op_t.
 * @param name Nom de l'opération : la fonction générée est tensor_<name>_broadcast(a, b).
 * @param op_i Calcul sur les entiers (non utilisé ici).
 * @param op_f Calcul sur les flottants (non utilisé ici).
 * @return La fonction générée retourne un nouveau tenseur contigu, ou NULL en cas d'échec.
 * @note Les shapes sont alignées à droite ; elles doivent être égales, ou l'une
 * des deux vaut 1. Le résultat prend la shape commune et le dtype promu.
 */
#define BINARY_OP(enu, name, op_i, op_f)                                        \
tensor_t *tensor_##name##_broadcast(const tensor_t *a, const tensor_t *b)       \
{                                                                               \
    return tensor_broadcast_elementwise("tensor_" #name "_broadcast", a, b,     \
        enu, NULL);                                                             \
}
#include "binary_op_list.def"
#undef BINARY_OP
