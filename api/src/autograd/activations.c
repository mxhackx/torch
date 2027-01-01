/**
 * @file
 * @brief Activations du graphe, générées depuis fused_op_list.def.
 */
#include "main.h"
#include "../../activation/include/proto.h"

/**
 * @name Activations fusionnées
 * Une fonction autograd_<nom> par activation de activation/ : la valeur vient de
 * activation_<nom>, la dérivée de activation_<nom>_grad (voir rules.c).
 * Pas de paramètre : x. Avec alpha : x et alpha, constante de rang 0 en parent.
 * @{
 */
    #define FUSED_WRAP_ACT_0(n, N) \
autograd_node_t *autograd_##n(autograd_node_t *x) \
{ \
    return autograd_unary_op("autograd_" #n, AG_##N, activation_##n, x); \
}
    #define FUSED_WRAP_ACT_ROWS(n, N) FUSED_WRAP_ACT_0(n, N)
    #define FUSED_WRAP_ACT_1(n, N) \
autograd_node_t *autograd_##n(autograd_node_t *x, double alpha) \
{ \
    if (!autograd_check_operands("autograd_" #n, 1, &x)) \
        return NULL; \
    return autograd_fused(AG_##N, activation_##n(x->value, alpha), 1, &x, 1, &alpha, -1); \
}
    #define FUSED_WRAP_LOSS_L0(n, N)
    #define FUSED_WRAP_LOSS_L1(n, N)
    #define FUSED_WRAP_LOSS_L2(n, N)
    #define FUSED_WRAP_LOSS_LW(n, N)
    #define FUSED_WRAP_LOSS_P0(n, N)
    #define FUSED_WRAP_LOSS_P1(n, N)
    #define FUSED_WRAP_LOSS_P2(n, N)
    #define FUSED_WRAP_LOSS_COS(n, N)
    #define FUSED_WRAP_LOSS_TRI(n, N)
    #define FUSED_OP(kind, name, enu) FUSED_WRAP_##kind(name, enu)
    #include "fused_op_list.def"
    #undef FUSED_OP
/** @} */
