/**
 * @file
 * @brief Prototypes du module loss : fonctions de perte.
 */
#ifndef LOSS_PROTO_H
    #define LOSS_PROTO_H
    #include "struct.h"

/*
 * Convention : loss_xxx(pred, target, reduction) renvoie un nouveau tenseur
 * float64 (à libérer avec tensor_release), ou NULL avec set_error.
 * pred et target ont la même forme. reduction : reduction_t.
 *
 * L'autograd (gradient de chaque perte) est prévu dans une structure à part,
 * non décidée : ce module ne contient que les calculs « avant » (forward).
 */

/*
 * ============================ À IMPLÉMENTER ============================
 *
 * Outil interne (reduce.c), sans API :
 * tensor_t *loss_reduce(const char *caller, tensor_t *elementwise,
 *                       reduction_t reduction);
 *
 * Régression (regression.c, robust.c) :
 * API tensor_t *loss_mse(const tensor_t *pred, const tensor_t *target,
 *                        reduction_t reduction);
 * API tensor_t *loss_mae(...);
 * API tensor_t *loss_huber(..., double delta);
 * API tensor_t *loss_smooth_l1(..., double beta);
 * API tensor_t *loss_log_cosh(...);
 *
 * Binaire (binary.c) :
 * API tensor_t *loss_bce(...);
 * API tensor_t *loss_bce_with_logits(...);
 * API tensor_t *loss_hinge(...);
 * API tensor_t *loss_squared_hinge(...);
 *
 * Multiclasse (multiclass.c, une fonction longue seule dans son fichier) :
 * API tensor_t *loss_cross_entropy(...);
 * API tensor_t *loss_nll(...);
 * API tensor_t *loss_focal(..., double gamma);
 *
 * Divergences (divergence.c) :
 * API tensor_t *loss_kl_div(...);
 * API tensor_t *loss_poisson_nll(...);
 *
 * Dépendance : cross_entropy, bce_with_logits et kl_div demandent
 * stats_logsumexp (stats, niveau 1). loss s'appuie sur stats, jamais l'inverse.
 */

#endif
