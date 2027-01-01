/**
 * @file
 * @brief Prototypes du module autograd : graphe de calcul et rétropropagation.
 */
#ifndef AUTOGRAD_PROTO_H
    #define AUTOGRAD_PROTO_H
    #include "struct.h"
    #include "../../tensor/include/macros.h"

/*
 * Principe : chaque opération crée un autograd_node_t qui garde ses parents,
 * son op et sa valeur. autograd_backward(racine) parcourt le graphe par id
 * décroissant et ajoute la contribution de chaque nœud au gradient de ses
 * parents, selon la règle de son op. Les nœuds sont comptés en références,
 * comme tensor_t et storage_t. Les pertes de loss/ appellent ces opérations
 * pour être différentiables.
 *
 * Les constantes (a * 2.0) sont des feuilles de rang 0 sans gradient : il n'y
 * a donc pas d'opération « scalaire ». Toutes les opérations binaires
 * diffusent leurs entrées (broadcast).
 */

/* Cycle de vie : feuilles, comptage de références, accès */
API autograd_node_t *autograd_leaf(tensor_t *value, bool requires_grad);
API autograd_node_t *autograd_constant(double value, dtype_t dtype);
API autograd_node_t *autograd_retain(autograd_node_t *node);
API void autograd_release(autograd_node_t *node);
API tensor_t *autograd_value(const autograd_node_t *node);
API tensor_t *autograd_grad(const autograd_node_t *node);

/* Mode sans gradient : les opérations ne créent plus de graphe (inférence) */
API bool autograd_set_grad_enabled(bool enabled);
API bool autograd_is_grad_enabled(void);

/* Opérations, une par autograd_op_t : celles de tensor qui se dérivent */

/* Binaires élément par élément (diffusion) */
API autograd_node_t *autograd_add(autograd_node_t *a, autograd_node_t *b);
API autograd_node_t *autograd_sub(autograd_node_t *a, autograd_node_t *b);
API autograd_node_t *autograd_mul(autograd_node_t *a, autograd_node_t *b);
API autograd_node_t *autograd_div(autograd_node_t *a, autograd_node_t *b);
API autograd_node_t *autograd_mod(autograd_node_t *a, autograd_node_t *b);
API autograd_node_t *autograd_pow(autograd_node_t *a, autograd_node_t *b);
API autograd_node_t *autograd_maximum(autograd_node_t *a, autograd_node_t *b);
API autograd_node_t *autograd_minimum(autograd_node_t *a, autograd_node_t *b);

/* Unaires élément par élément */
API autograd_node_t *autograd_neg(autograd_node_t *a);
API autograd_node_t *autograd_abs(autograd_node_t *a);
API autograd_node_t *autograd_log(autograd_node_t *a);
API autograd_node_t *autograd_exp(autograd_node_t *a);
API autograd_node_t *autograd_sqrt(autograd_node_t *a);
API autograd_node_t *autograd_square(autograd_node_t *a);
API autograd_node_t *autograd_sign(autograd_node_t *a);

/* Produits */
API autograd_node_t *autograd_matmul(autograd_node_t *a, autograd_node_t *b);
API autograd_node_t *autograd_dot(autograd_node_t *a, autograd_node_t *b);

/* Réductions sur un axe */
API autograd_node_t *autograd_sum(autograd_node_t *a, int axis, bool keepdim);
API autograd_node_t *autograd_mean(autograd_node_t *a, int axis, bool keepdim);
API autograd_node_t *autograd_max(autograd_node_t *a, int axis, bool keepdim);
API autograd_node_t *autograd_min(autograd_node_t *a, int axis, bool keepdim);

/* Forme et vues : le gradient suit le chemin inverse */
API autograd_node_t *autograd_transpose(autograd_node_t *a, uint8_t dim0, uint8_t dim1);
API autograd_node_t *autograd_unsqueeze(autograd_node_t *a, uint8_t dim);
API autograd_node_t *autograd_squeeze(autograd_node_t *a);
API autograd_node_t *autograd_expand(autograd_node_t *a, uint8_t ndim, const uint64_t *shape);
API autograd_node_t *autograd_contiguous(autograd_node_t *a);
API autograd_node_t *autograd_cast(autograd_node_t *a, dtype_t dtype);

/*
 * Activations et pertes (générées depuis fused_op_list.def). Chacune calcule sa
 * valeur avec activation_<nom> ou loss_<nom>, puis crée un nœud fusionné : la
 * rétropropagation appelle leur dérivée (activation_<nom>_grad, loss_<nom>_grad)
 * au lieu de descendre dans un graphe d'opérations.
 *   autograd_<nom>(x)                                       activations
 *   autograd_<nom>(x, alpha)                                leaky_relu, elu
 *   autograd_loss_<nom>(pred, target, [réels], reduction)   pertes
 * reduction est un reduction_t de loss/ (REDUCTION_NONE, MEAN, SUM). Les réels
 * (alpha, delta, margin...) deviennent des constantes de rang 0. Une cible ou un
 * poids ne reçoit jamais de gradient.
 */
    #define FUSED_PROTO_ACT_0(n) API autograd_node_t *autograd_##n(autograd_node_t *x);
    #define FUSED_PROTO_ACT_ROWS(n) FUSED_PROTO_ACT_0(n)
    #define FUSED_PROTO_ACT_1(n) API autograd_node_t *autograd_##n(autograd_node_t *x, double alpha);
    #define FUSED_PROTO_LOSS_L0(n) \
API autograd_node_t *autograd_loss_##n(autograd_node_t *pred, autograd_node_t *target, int reduction);
    #define FUSED_PROTO_LOSS_L1(n) \
API autograd_node_t *autograd_loss_##n(autograd_node_t *pred, autograd_node_t *target, double p, \
                                       int reduction);
    #define FUSED_PROTO_LOSS_L2(n) \
API autograd_node_t *autograd_loss_##n(autograd_node_t *pred, autograd_node_t *target, double a, \
                                       double b, int reduction);
    #define FUSED_PROTO_LOSS_LW(n) \
API autograd_node_t *autograd_loss_##n(autograd_node_t *pred, autograd_node_t *target, \
                                       autograd_node_t *weight, int reduction);
    #define FUSED_PROTO_LOSS_P0(n) \
API autograd_node_t *autograd_loss_##n(autograd_node_t *pred, autograd_node_t *target);
    #define FUSED_PROTO_LOSS_P1(n) \
API autograd_node_t *autograd_loss_##n(autograd_node_t *pred, autograd_node_t *target, double p);
    #define FUSED_PROTO_LOSS_P2(n) \
API autograd_node_t *autograd_loss_##n(autograd_node_t *pred, autograd_node_t *target, double a, \
                                       double b);
    #define FUSED_PROTO_LOSS_COS(n) \
API autograd_node_t *autograd_loss_##n(autograd_node_t *pred, autograd_node_t *target, int label, \
                                       double margin);
    #define FUSED_PROTO_LOSS_TRI(n) \
API autograd_node_t *autograd_loss_##n(autograd_node_t *anchor, autograd_node_t *positive, \
                                       autograd_node_t *negative, double margin);
    #define FUSED_OP(kind, name, enu) FUSED_PROTO_##kind(name)
    #include "fused_op_list.def"
    #undef FUSED_OP

/* À IMPLÉMENTER : rétropropagation */
/* Dérive depuis root (une perte scalaire) : remplit le grad des nœuds requires_grad */
API bool autograd_backward(autograd_node_t *root);
/* Efface le gradient d'un nœud, avant une nouvelle passe */
API void autograd_zero_grad(autograd_node_t *node);

/* Internes, sans API */

/* Crée un nœud de op avec nparents parents (retenus), le prochain id et requires_grad déduit des parents */
autograd_node_t *autograd_node_new(autograd_op_t op, tensor_t *value, uint8_t nparents,
                                   autograd_node_t *const *parents);
/* Enregistre value dans le graphe : nœud d'op avec ses parents, ou simple feuille en mode sans gradient */
autograd_node_t *autograd_record(autograd_op_t op, tensor_t *value, uint8_t nparents,
                                 autograd_node_t *const *parents);
/* Opération à deux entrées : calcule fn(a, b) puis l'enregistre ; caller nomme la fonction dans les erreurs */
autograd_node_t *autograd_binary_op(const char *caller, autograd_op_t op, autograd_binary_fn_t fn,
                                    autograd_node_t *a, autograd_node_t *b);
/* Opération à une entrée : calcule fn(a) puis l'enregistre */
autograd_node_t *autograd_unary_op(const char *caller, autograd_op_t op, autograd_unary_fn_t fn,
                                   autograd_node_t *a);
/* Réduction sur un axe : normalise l'axe, calcule fn(a, axis, keepdim), puis l'enregistre avec axes et keepdim */
autograd_node_t *autograd_reduce_op(const char *caller, autograd_op_t op, autograd_reduce_fn_t fn,
                                    autograd_node_t *a, int axis, bool keepdim);
/* Prochain identifiant de nœud, croissant, un compteur par thread */
uint64_t autograd_next_id(void);

/* Opération fusionnée : enregistre value avec les nœuds puis les réels en constantes de rang 0.
 * reduction >= 0 est mémorisée dans axes[0]. Prend possession de value. */
autograd_node_t *autograd_fused(autograd_op_t op, tensor_t *value, uint8_t nnodes,
                                autograd_node_t *const *nodes, uint8_t nparams,
                                const double *params, int reduction);
/* Vérifie que n opérandes ne sont pas NULL */
bool autograd_check_operands(const char *caller, uint8_t n, autograd_node_t *const *nodes);
/* Règle de rétropropagation d'une opération fusionnée, NULL pour une autre opération */
autograd_fused_rule_t autograd_fused_rule(autograd_op_t op);

/* À IMPLÉMENTER : internes de la rétropropagation */

/* Ajoute contribution à node->grad (le crée à zéro s'il n'existe pas) */
bool autograd_accumulate(autograd_node_t *node, const tensor_t *contribution);
/* Somme grad sur les axes diffusés pour retrouver la forme d'un parent */
tensor_t *autograd_unbroadcast(const tensor_t *grad, uint8_t ndim, const uint64_t *shape);
/* Règle de rétropropagation de node : le switch sur node->op */
bool autograd_apply_rule(autograd_node_t *node);
/* Nœuds atteignables depuis root avec requires_grad, triés par id décroissant */
autograd_node_t **autograd_collect(autograd_node_t *root, size_t *count);

#endif
