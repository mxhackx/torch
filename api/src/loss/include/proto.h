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

/* Régression */
API tensor_t *loss_mse(const tensor_t *pred, const tensor_t *target, reduction_t reduction);
API tensor_t *loss_mse_grad(const tensor_t *pred, const tensor_t *target, reduction_t reduction);
API tensor_t *loss_mae(const tensor_t *pred, const tensor_t *target, reduction_t reduction);
API tensor_t *loss_mae_grad(const tensor_t *pred, const tensor_t *target, reduction_t reduction);
API tensor_t *loss_huber(const tensor_t *pred, const tensor_t *target, double delta,
                         reduction_t reduction);
API tensor_t *loss_huber_grad(const tensor_t *pred, const tensor_t *target, double delta,
                              reduction_t reduction);
API tensor_t *loss_smooth_l1(const tensor_t *pred, const tensor_t *target, double beta,
                             reduction_t reduction);
API tensor_t *loss_smooth_l1_grad(const tensor_t *pred, const tensor_t *target, double beta,
                                  reduction_t reduction);
API tensor_t *loss_log_cosh(const tensor_t *pred, const tensor_t *target, reduction_t reduction);
API tensor_t *loss_log_cosh_grad(const tensor_t *pred, const tensor_t *target,
                                 reduction_t reduction);
API tensor_t *loss_poisson(const tensor_t *pred, const tensor_t *target, reduction_t reduction);
API tensor_t *loss_poisson_grad(const tensor_t *pred, const tensor_t *target,
                                reduction_t reduction);
API tensor_t *loss_mape(const tensor_t *pred, const tensor_t *target, reduction_t reduction);
API tensor_t *loss_mape_grad(const tensor_t *pred, const tensor_t *target, reduction_t reduction);
API tensor_t *loss_mspe(const tensor_t *pred, const tensor_t *target, reduction_t reduction);
API tensor_t *loss_mspe_grad(const tensor_t *pred, const tensor_t *target, reduction_t reduction);
API tensor_t *loss_msle(const tensor_t *pred, const tensor_t *target, reduction_t reduction);
API tensor_t *loss_msle_grad(const tensor_t *pred, const tensor_t *target, reduction_t reduction);
API tensor_t *loss_pinball(const tensor_t *pred, const tensor_t *target, double q,
                           reduction_t reduction);
API tensor_t *loss_pinball_grad(const tensor_t *pred, const tensor_t *target, double q,
                                reduction_t reduction);
API tensor_t *loss_weighted_mse(const tensor_t *pred, const tensor_t *target,
                                const tensor_t *weight, reduction_t reduction);
API tensor_t *loss_weighted_mse_grad(const tensor_t *pred, const tensor_t *target,
                                     const tensor_t *weight, reduction_t reduction);
API tensor_t *loss_rmse(const tensor_t *pred, const tensor_t *target);
API tensor_t *loss_rmse_grad(const tensor_t *pred, const tensor_t *target);

/* Binaire et marges */
API tensor_t *loss_bce(const tensor_t *pred, const tensor_t *target, reduction_t reduction);
API tensor_t *loss_bce_grad(const tensor_t *pred, const tensor_t *target, reduction_t reduction);
API tensor_t *loss_bce_with_logits(const tensor_t *pred, const tensor_t *target,
                                   reduction_t reduction);
API tensor_t *loss_bce_with_logits_grad(const tensor_t *pred, const tensor_t *target,
                                        reduction_t reduction);
API tensor_t *loss_hinge(const tensor_t *pred, const tensor_t *target, reduction_t reduction);
API tensor_t *loss_hinge_grad(const tensor_t *pred, const tensor_t *target, reduction_t reduction);
API tensor_t *loss_squared_hinge(const tensor_t *pred, const tensor_t *target,
                                 reduction_t reduction);
API tensor_t *loss_squared_hinge_grad(const tensor_t *pred, const tensor_t *target,
                                      reduction_t reduction);
API tensor_t *loss_exponential(const tensor_t *pred, const tensor_t *target,
                               reduction_t reduction);
API tensor_t *loss_exponential_grad(const tensor_t *pred, const tensor_t *target,
                                    reduction_t reduction);
API tensor_t *loss_focal(const tensor_t *pred, const tensor_t *target, double alpha,
                         double gamma, reduction_t reduction);
API tensor_t *loss_focal_grad(const tensor_t *pred, const tensor_t *target, double alpha,
                              double gamma, reduction_t reduction);

/* Distributions : la dernière dimension est celle des classes, une ligne est un échantillon */
API tensor_t *loss_kl_div(const tensor_t *pred, const tensor_t *target, reduction_t reduction);
API tensor_t *loss_kl_div_grad(const tensor_t *pred, const tensor_t *target,
                               reduction_t reduction);
API tensor_t *loss_cce(const tensor_t *pred, const tensor_t *target, reduction_t reduction);
API tensor_t *loss_cce_grad(const tensor_t *pred, const tensor_t *target, reduction_t reduction);

/* Classes : pred (..., classes) et labels (...), des indices entiers de classe */
API tensor_t *loss_cross_entropy(const tensor_t *pred, const tensor_t *labels,
                                 reduction_t reduction);
API tensor_t *loss_cross_entropy_grad(const tensor_t *pred, const tensor_t *labels,
                                      reduction_t reduction);
API tensor_t *loss_nll(const tensor_t *pred, const tensor_t *labels, reduction_t reduction);
API tensor_t *loss_nll_grad(const tensor_t *pred, const tensor_t *labels, reduction_t reduction);
API tensor_t *loss_sparse_cce(const tensor_t *pred, const tensor_t *labels,
                              reduction_t reduction);
API tensor_t *loss_sparse_cce_grad(const tensor_t *pred, const tensor_t *labels,
                                   reduction_t reduction);
API tensor_t *loss_brier(const tensor_t *pred, const tensor_t *labels, reduction_t reduction);
API tensor_t *loss_brier_grad(const tensor_t *pred, const tensor_t *labels,
                              reduction_t reduction);

/* Vecteurs : tout le tenseur est un seul vecteur, le résultat est un scalaire */
API tensor_t *loss_dice(const tensor_t *pred, const tensor_t *target, double epsilon);
API tensor_t *loss_dice_grad(const tensor_t *pred, const tensor_t *target, double epsilon);
API tensor_t *loss_wasserstein(const tensor_t *pred, const tensor_t *target);
API tensor_t *loss_wasserstein_grad(const tensor_t *pred, const tensor_t *target);
API tensor_t *loss_contrastive(const tensor_t *pred, const tensor_t *target, double label,
                               double margin);
API tensor_t *loss_contrastive_grad(const tensor_t *pred, const tensor_t *target, double label,
                                    double margin);
API tensor_t *loss_cosine_embedding(const tensor_t *pred, const tensor_t *target, int label,
                                    double margin);
API tensor_t *loss_cosine_embedding_grad(const tensor_t *pred, const tensor_t *target,
                                         int label, double margin);
/* Le gradient du triplet a la forme (3, n) : anchor, positive, negative */
API tensor_t *loss_triplet(const tensor_t *anchor, const tensor_t *positive,
                           const tensor_t *negative, double margin);
API tensor_t *loss_triplet_grad(const tensor_t *anchor, const tensor_t *positive,
                                const tensor_t *negative, double margin);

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
