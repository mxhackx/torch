/**
 * @file
 * @brief Prototypes du module loss : fonctions de perte et gradients.
 */
#ifndef LOSS_PROTO_H
    #define LOSS_PROTO_H
    #include "struct.h"

/*
 * Convention : chaque perte a deux fonctions jumelles.
 *   loss_xxx(pred, target, [paramètres], reduction)       la valeur
 *   loss_xxx_grad(pred, target, [paramètres], reduction)  sa dérivée par rapport à pred
 * pred et target ont la même forme. reduction : reduction_t.
 * Le résultat est un nouveau tenseur (à libérer avec tensor_release), de dtype
 * float32 si pred l'est, float64 sinon, ou NULL avec set_error.
 * Le gradient a la forme de pred. C'est celui de la valeur déjà réduite :
 * REDUCTION_MEAN inclut le facteur 1/N, REDUCTION_NONE et REDUCTION_SUM donnent
 * la dérivée de la somme des termes.
 */

/*
 * Prototypes générés depuis loss_op_list.def : pour chaque ligne LOSS_OP(genre, nom, ID),
 * loss_<nom> et loss_<nom>_grad, avec les paramètres du genre après pred et target :
 *   L0 reduction ; L1 p, reduction ; L2 a, b, reduction ; LW weight, reduction ;
 *   P0 rien ; P1 p ; P2 a, b ; COS label, margin ; TRI (anchor, positive, negative), margin.
 * Les sans réduction (P0, P1, P2, COS, TRI) retournent un scalaire. Le gradient
 * du triplet a la forme (3, n) : anchor, positive, negative.
 */
    #define LOSS_PROTO(n, args) \
API tensor_t *loss_##n args; \
API tensor_t *loss_##n##_grad args;
    #define LOSS_ARGS_L0 (const tensor_t *pred, const tensor_t *target, reduction_t reduction)
    #define LOSS_ARGS_L1 (const tensor_t *pred, const tensor_t *target, double p, \
                          reduction_t reduction)
    #define LOSS_ARGS_L2 (const tensor_t *pred, const tensor_t *target, double a, double b, \
                          reduction_t reduction)
    #define LOSS_ARGS_LW (const tensor_t *pred, const tensor_t *target, const tensor_t *weight, \
                          reduction_t reduction)
    #define LOSS_ARGS_P0 (const tensor_t *pred, const tensor_t *target)
    #define LOSS_ARGS_P1 (const tensor_t *pred, const tensor_t *target, double p)
    #define LOSS_ARGS_P2 (const tensor_t *pred, const tensor_t *target, double a, double b)
    #define LOSS_ARGS_COS (const tensor_t *pred, const tensor_t *target, int label, double margin)
    #define LOSS_ARGS_TRI (const tensor_t *anchor, const tensor_t *positive, \
                           const tensor_t *negative, double margin)
    #define LOSS_OP(kind, name, id) LOSS_PROTO(name, LOSS_ARGS_##kind)
    #include "loss_op_list.def"
    #undef LOSS_OP
    #undef LOSS_PROTO
    #undef LOSS_ARGS_L0
    #undef LOSS_ARGS_L1
    #undef LOSS_ARGS_L2
    #undef LOSS_ARGS_LW
    #undef LOSS_ARGS_P0
    #undef LOSS_ARGS_P1
    #undef LOSS_ARGS_P2
    #undef LOSS_ARGS_COS
    #undef LOSS_ARGS_TRI

/* Internes, sans API */

/* Vérifie deux tenseurs de même forme, non vides */
bool loss_check_pair(const char *caller, const tensor_t *pred, const tensor_t *target);
/* Vérifie un mode de réduction */
bool loss_check_reduction(const char *caller, reduction_t reduction);
/* Somme (REDUCTION_SUM) ou moyenne (REDUCTION_MEAN) de n valeurs */
double loss_fold(const double *values, size_t n, reduction_t reduction);
/* Facteur du gradient : 1/n pour REDUCTION_MEAN, 1 sinon */
double loss_scale(reduction_t reduction, size_t n);
/* Crée un tenseur float32 (si like l'est) ou float64 avec ces valeurs */
tensor_t *loss_make(dtype_t like, uint8_t ndim, const uint64_t *shape, const double *values);
/* Vérifie deux tenseurs de même forme et les copie en float64 contigu (à libérer) */
bool loss_load_pair(const char *caller, const tensor_t *pred, const tensor_t *target,
                    tensor_t **p, tensor_t **t);
/* Calcule les n termes (ou leurs dérivées) d'une perte élément par élément */
bool loss_fill_terms(const char *caller, size_t n, const double *pred, const double *target,
                     loss_term_fn fn, const double *params, bool want_grad, double *out);
/* Ramène n termes (ou dérivées) au résultat de la réduction demandée ; modifie buf */
tensor_t *loss_finish(const tensor_t *pred, double *buf, size_t n, reduction_t reduction,
                      bool want_grad);
/* Moteur des pertes élément par élément */
tensor_t *loss_elementwise(const char *caller, const tensor_t *pred, const tensor_t *target,
                           loss_term_fn fn, const double *params, reduction_t reduction,
                           bool want_grad);
/* Moteur des pertes sommées par ligne (dernière dimension) puis réduites */
tensor_t *loss_rowwise(const char *caller, const tensor_t *pred, const tensor_t *target,
                       loss_term_fn fn, const double *params, reduction_t reduction,
                       bool want_grad);
/* Moteur des pertes d'une ligne de scores et d'une classe entière */
tensor_t *loss_indexed(const char *caller, const tensor_t *pred, const tensor_t *labels,
                       loss_row_fn fn, reduction_t reduction, bool want_grad);

#endif
