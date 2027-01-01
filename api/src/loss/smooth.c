/**
 * @file
 * @brief Pertes log_cosh et poisson avec leurs gradients.
 */
#include "main.h"
#include <math.h>

/**
 * @brief Terme de loss_log_cosh : valeur et dérivée pour un couple (pred, target).
 * @param caller Nom de la fonction publique, pour les erreurs.
 * @param p Prédiction.
 * @param t Cible.
 * @param a Paramètres de la perte (aucun).
 * @param value Reçoit la valeur du terme.
 * @param grad Reçoit sa dérivée par rapport à p.
 * @return true si le couple est valide, false sinon (set_error).
 */
static bool log_cosh_term(const char *caller, double p, double t, const double *a, double *value,
                       double *grad)
{
    (void)caller;
    (void)a;

    double e = p - t;
    double ae = fabs(e);

    *value = ae + log1p(exp(-2.0 * ae)) - log(2.0);
    *grad = tanh(e);
    return true;
}

/**
 * @brief Terme de loss_poisson : valeur et dérivée pour un couple (pred, target).
 * @param caller Nom de la fonction publique, pour les erreurs.
 * @param p Prédiction.
 * @param t Cible.
 * @param a Paramètres de la perte (aucun).
 * @param value Reçoit la valeur du terme.
 * @param grad Reçoit sa dérivée par rapport à p.
 * @return true si le couple est valide, false sinon (set_error).
 */
static bool poisson_term(const char *caller, double p, double t, const double *a, double *value,
                       double *grad)
{
    (void)a;

    if (!(p > 0.0) || !isfinite(p)){
        set_error("%s: pred must be positive and finite, got %g", caller, p);
        return false;
    }
    *value = p - t * log(p);
    *grad = 1.0 - t / p;
    return true;
}

/**
 * @brief Perte log-cosh : log(cosh(pred - target)).
 * @param pred Prédictions.
 * @param target Cibles, de la forme de pred.
 * @param reduction Mode de réduction.
 * @return Un nouveau tenseur (float32 si pred l'est, sinon float64), ou NULL (set_error).
 * @note Écrite sans cosh, qui déborde pour un grand écart.
 */
tensor_t *loss_log_cosh(const tensor_t *pred, const tensor_t *target, reduction_t reduction)
{
    return loss_elementwise("loss_log_cosh", pred, target, log_cosh_term, NULL, reduction, false);
}

/**
 * @brief Gradient de loss_log_cosh par rapport à pred.
 * @param pred Prédictions.
 * @param target Cibles, de la forme de pred.
 * @param reduction Mode de réduction.
 * @return Un tenseur de la forme de pred, ou NULL (set_error).
 * @note Dérivée de la valeur réduite : REDUCTION_MEAN divise par le nombre de éléments, REDUCTION_NONE donne celle de la somme des termes.
 */
tensor_t *loss_log_cosh_grad(const tensor_t *pred, const tensor_t *target, reduction_t reduction)
{
    return loss_elementwise("loss_log_cosh_grad", pred, target, log_cosh_term, NULL, reduction, true);
}

/**
 * @brief Log-vraisemblance négative de Poisson : pred - target log(pred).
 * @param pred Prédictions.
 * @param target Cibles, de la forme de pred.
 * @param reduction Mode de réduction.
 * @return Un nouveau tenseur (float32 si pred l'est, sinon float64), ou NULL (set_error).
 * @note pred doit être strictement positif.
 */
tensor_t *loss_poisson(const tensor_t *pred, const tensor_t *target, reduction_t reduction)
{
    return loss_elementwise("loss_poisson", pred, target, poisson_term, NULL, reduction, false);
}

/**
 * @brief Gradient de loss_poisson par rapport à pred.
 * @param pred Prédictions.
 * @param target Cibles, de la forme de pred.
 * @param reduction Mode de réduction.
 * @return Un tenseur de la forme de pred, ou NULL (set_error).
 * @note Dérivée de la valeur réduite : REDUCTION_MEAN divise par le nombre de éléments, REDUCTION_NONE donne celle de la somme des termes.
 */
tensor_t *loss_poisson_grad(const tensor_t *pred, const tensor_t *target, reduction_t reduction)
{
    return loss_elementwise("loss_poisson_grad", pred, target, poisson_term, NULL, reduction, true);
}
