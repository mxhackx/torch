/**
 * @file
 * @brief Pertes du graphe, générées depuis fused_op_list.def.
 */
#include "main.h"
#include "../../loss/include/proto.h"

/**
 * @name Pertes fusionnées
 * Une fonction autograd_loss_<nom> par perte de loss/ : la valeur vient de
 * loss_<nom>, le gradient de loss_<nom>_grad (voir rules.c). pred et target sont
 * les deux premiers parents, les réels viennent ensuite en constantes de rang 0.
 * reduction est mémorisée dans axes[0].
 * @{
 */
    #define FUSED_WRAP_ACT_0(n, N)
    #define FUSED_WRAP_ACT_ROWS(n, N)
    #define FUSED_WRAP_ACT_1(n, N)
    #define FUSED_WRAP_LOSS_L0(n, N) \
autograd_node_t *autograd_loss_##n(autograd_node_t *pred, autograd_node_t *target, int reduction) \
{ \
    autograd_node_t *in[2] = {pred, target}; \
    if (!autograd_check_operands("autograd_loss_" #n, 2, in)) \
        return NULL; \
    return autograd_fused(AG_##N, loss_##n(pred->value, target->value, (reduction_t)reduction), \
                          2, in, 0, NULL, reduction); \
}
    #define FUSED_WRAP_LOSS_L1(n, N) \
autograd_node_t *autograd_loss_##n(autograd_node_t *pred, autograd_node_t *target, double p, \
                                   int reduction) \
{ \
    autograd_node_t *in[2] = {pred, target}; \
    if (!autograd_check_operands("autograd_loss_" #n, 2, in)) \
        return NULL; \
    return autograd_fused(AG_##N, loss_##n(pred->value, target->value, p, (reduction_t)reduction), \
                          2, in, 1, &p, reduction); \
}
    #define FUSED_WRAP_LOSS_L2(n, N) \
autograd_node_t *autograd_loss_##n(autograd_node_t *pred, autograd_node_t *target, double a, \
                                   double b, int reduction) \
{ \
    autograd_node_t *in[2] = {pred, target}; \
    const double ps[2] = {a, b}; \
    if (!autograd_check_operands("autograd_loss_" #n, 2, in)) \
        return NULL; \
    return autograd_fused(AG_##N, \
                          loss_##n(pred->value, target->value, a, b, (reduction_t)reduction), \
                          2, in, 2, ps, reduction); \
}
    #define FUSED_WRAP_LOSS_LW(n, N) \
autograd_node_t *autograd_loss_##n(autograd_node_t *pred, autograd_node_t *target, \
                                   autograd_node_t *weight, int reduction) \
{ \
    autograd_node_t *in[3] = {pred, target, weight}; \
    if (!autograd_check_operands("autograd_loss_" #n, 3, in)) \
        return NULL; \
    return autograd_fused(AG_##N, loss_##n(pred->value, target->value, weight->value, \
                                           (reduction_t)reduction), 3, in, 0, NULL, reduction); \
}
    #define FUSED_WRAP_LOSS_P0(n, N) \
autograd_node_t *autograd_loss_##n(autograd_node_t *pred, autograd_node_t *target) \
{ \
    autograd_node_t *in[2] = {pred, target}; \
    if (!autograd_check_operands("autograd_loss_" #n, 2, in)) \
        return NULL; \
    return autograd_fused(AG_##N, loss_##n(pred->value, target->value), 2, in, 0, NULL, -1); \
}
    #define FUSED_WRAP_LOSS_P1(n, N) \
autograd_node_t *autograd_loss_##n(autograd_node_t *pred, autograd_node_t *target, double p) \
{ \
    autograd_node_t *in[2] = {pred, target}; \
    if (!autograd_check_operands("autograd_loss_" #n, 2, in)) \
        return NULL; \
    return autograd_fused(AG_##N, loss_##n(pred->value, target->value, p), 2, in, 1, &p, -1); \
}
    #define FUSED_WRAP_LOSS_P2(n, N) \
autograd_node_t *autograd_loss_##n(autograd_node_t *pred, autograd_node_t *target, double a, \
                                   double b) \
{ \
    autograd_node_t *in[2] = {pred, target}; \
    const double ps[2] = {a, b}; \
    if (!autograd_check_operands("autograd_loss_" #n, 2, in)) \
        return NULL; \
    return autograd_fused(AG_##N, loss_##n(pred->value, target->value, a, b), 2, in, 2, ps, -1); \
}
    #define FUSED_WRAP_LOSS_COS(n, N) \
autograd_node_t *autograd_loss_##n(autograd_node_t *pred, autograd_node_t *target, int label, \
                                   double margin) \
{ \
    autograd_node_t *in[2] = {pred, target}; \
    const double ps[2] = {(double)label, margin}; \
    if (!autograd_check_operands("autograd_loss_" #n, 2, in)) \
        return NULL; \
    return autograd_fused(AG_##N, loss_##n(pred->value, target->value, label, margin), \
                          2, in, 2, ps, -1); \
}
    #define FUSED_WRAP_LOSS_TRI(n, N) \
autograd_node_t *autograd_loss_##n(autograd_node_t *anchor, autograd_node_t *positive, \
                                   autograd_node_t *negative, double margin) \
{ \
    autograd_node_t *in[3] = {anchor, positive, negative}; \
    if (!autograd_check_operands("autograd_loss_" #n, 3, in)) \
        return NULL; \
    return autograd_fused(AG_##N, loss_##n(anchor->value, positive->value, negative->value, \
                                           margin), 3, in, 1, &margin, -1); \
}
    #define FUSED_OP(kind, name, enu) FUSED_WRAP_##kind(name, enu)
    #include "fused_op_list.def"
    #undef FUSED_OP
/** @} */
