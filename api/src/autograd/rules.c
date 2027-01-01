/**
 * @file
 * @brief Règles de rétropropagation des opérations fusionnées (activations et pertes).
 */
#include "main.h"
#include "../../activation/include/proto.h"
#include "../../loss/include/proto.h"

/**
 * @brief Lit un paramètre réel, stocké dans un parent constant de rang 0.
 * @param node Nœud fusionné.
 * @param index Indice du parent constant.
 * @return La valeur du paramètre.
 */
static double param(const autograd_node_t *node, size_t index)
{
    double value = 0.0;

    tensor_get(node->parents[index]->value, NULL, 0, &value);
    return value;
}

/**
 * @brief Mode de réduction mémorisé dans un nœud de perte.
 * @param node Nœud de perte.
 * @return Le mode, dans axes[0].
 */
static reduction_t reduction_of(const autograd_node_t *node)
{
    return (reduction_t)node->axes[0];
}

/**
 * @brief Multiplie la dérivée d'une perte par le gradient amont du nœud.
 * @param node Nœud fusionné : node->grad est le gradient amont.
 * @param g Dérivée, prise en main (libérée ici), NULL si son calcul a échoué.
 * @param out Reçoit le produit.
 * @return true en cas de succès, false sinon (set_error).
 * @note Quand la perte a perdu la dernière dimension (lignes avec REDUCTION_NONE),
 * le gradient amont gagne un axe de taille 1 pour se diffuser sur les classes.
 */
static bool scale(const autograd_node_t *node, tensor_t *g, tensor_t **out)
{
    const tensor_t *up = node->grad;
    tensor_t *view = NULL;

    if (!g)
        return false;
    if (!node->grad){
        set_error("autograd_fused_rule: the upstream gradient of the node is missing");
        tensor_release(g);
        return false;
    }
    if (tensor_ndim(node->grad) + 1 == tensor_ndim(g)){
        view = tensor_unsqueeze(node->grad, tensor_ndim(node->grad));
        up = view;
    }
    *out = up ? tensor_mul_broadcast(g, up) : NULL;
    tensor_release(view);
    tensor_release(g);
    return *out != NULL;
}

/**
 * @brief Contribution d'une ligne du gradient du triplet à un de ses trois parents.
 * @param node Nœud du triplet : parents anchor, positive, negative, marge.
 * @param parent Parent (0 à 2) dont on veut le gradient.
 * @param out Reçoit le gradient amont multiplié par la ligne, de la forme du parent.
 * @return true en cas de succès, false sinon (set_error).
 */
static bool triplet_rule(const autograd_node_t *node, size_t parent, tensor_t **out)
{
    const tensor_t *like = node->parents[parent]->value;
    tensor_t *g = loss_triplet_grad(node->parents[0]->value, node->parents[1]->value,
                                    node->parents[2]->value, param(node, 3));
    tensor_t *row = g ? tensor_narrow(g, 0, (int64_t)parent, 1) : NULL;
    tensor_t *shaped = NULL;
    int64_t shape[UINT8_MAX];

    for (uint8_t i = 0; row && i < tensor_ndim(like); i++)
        shape[i] = (int64_t)tensor_shape(like)[i];
    if (row)
        shaped = tensor_reshape(row, tensor_ndim(like), shape);
    tensor_release(row);
    tensor_release(g);
    return scale(node, shaped, out);
}

/* Règle d'un parent sans gradient : la cible, un poids ou une constante. */
#define FUSED_NO_GRAD(parent, out) \
    if ((parent) != 0){ \
        *(out) = NULL; \
        return true; \
    }

#define FUSED_RULE_HEAD(N) \
static bool rule_##N(const autograd_node_t *node, size_t parent, tensor_t **out) \
{ \
    *out = NULL; \
    FUSED_NO_GRAD(parent, out)

#define FUSED_X(node) ((node)->parents[0]->value)
#define FUSED_T(node) ((node)->parents[1]->value)

/**
 * @name Règles générées
 * Une règle rule_<ENUM> par opération de fused_op_list.def.
 * @{
 */
    #define FUSED_RULE_ACT_0(n, N) \
FUSED_RULE_HEAD(N) \
    return scale(node, activation_##n##_grad(FUSED_X(node)), out); \
}
    #define FUSED_RULE_ACT_1(n, N) \
FUSED_RULE_HEAD(N) \
    return scale(node, activation_##n##_grad(FUSED_X(node), param(node, 1)), out); \
}
    #define FUSED_RULE_ACT_ROWS(n, N) \
FUSED_RULE_HEAD(N) \
    *out = activation_##n##_grad(FUSED_X(node), node->grad); \
    return *out != NULL; \
}
    #define FUSED_RULE_LOSS_L0(n, N) \
FUSED_RULE_HEAD(N) \
    return scale(node, loss_##n##_grad(FUSED_X(node), FUSED_T(node), reduction_of(node)), out); \
}
    #define FUSED_RULE_LOSS_L1(n, N) \
FUSED_RULE_HEAD(N) \
    return scale(node, loss_##n##_grad(FUSED_X(node), FUSED_T(node), param(node, 2), \
                                       reduction_of(node)), out); \
}
    #define FUSED_RULE_LOSS_L2(n, N) \
FUSED_RULE_HEAD(N) \
    return scale(node, loss_##n##_grad(FUSED_X(node), FUSED_T(node), param(node, 2), \
                                       param(node, 3), reduction_of(node)), out); \
}
    #define FUSED_RULE_LOSS_LW(n, N) \
FUSED_RULE_HEAD(N) \
    return scale(node, loss_##n##_grad(FUSED_X(node), FUSED_T(node), node->parents[2]->value, \
                                       reduction_of(node)), out); \
}
    #define FUSED_RULE_LOSS_P0(n, N) \
FUSED_RULE_HEAD(N) \
    return scale(node, loss_##n##_grad(FUSED_X(node), FUSED_T(node)), out); \
}
    #define FUSED_RULE_LOSS_P1(n, N) \
FUSED_RULE_HEAD(N) \
    return scale(node, loss_##n##_grad(FUSED_X(node), FUSED_T(node), param(node, 2)), out); \
}
    #define FUSED_RULE_LOSS_P2(n, N) \
FUSED_RULE_HEAD(N) \
    return scale(node, loss_##n##_grad(FUSED_X(node), FUSED_T(node), param(node, 2), \
                                       param(node, 3)), out); \
}
    #define FUSED_RULE_LOSS_COS(n, N) \
FUSED_RULE_HEAD(N) \
    return scale(node, loss_##n##_grad(FUSED_X(node), FUSED_T(node), (int)param(node, 2), \
                                       param(node, 3)), out); \
}
    #define FUSED_RULE_LOSS_TRI(n, N) \
static bool rule_##N(const autograd_node_t *node, size_t parent, tensor_t **out) \
{ \
    *out = NULL; \
    if (parent > 2) \
        return true; \
    return triplet_rule(node, parent, out); \
}
    #define FUSED_OP(kind, name, enu) FUSED_RULE_##kind(name, enu)
    #include "fused_op_list.def"
    #undef FUSED_OP
/** @} */

/**
 * @brief Règle de rétropropagation d'une opération fusionnée.
 * @param op Opération d'un nœud.
 * @return La règle, ou NULL si op n'est pas une activation ou une perte fusionnée.
 */
autograd_fused_rule_t autograd_fused_rule(autograd_op_t op)
{
    static const autograd_fused_rule_t rules[AG_COUNT] = {
    #define FUSED_OP(kind, name, enu) [AG_##enu] = rule_##enu,
    #include "fused_op_list.def"
    #undef FUSED_OP
    };

    if ((int)op < 0 || op >= AG_COUNT)
        return NULL;
    return rules[op];
}
