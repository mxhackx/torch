/**
 * @file
 * @brief Pertes mape et mspe avec leurs gradients.
 */
#include "main.h"
#include <math.h>

/**
 * @brief Terme de loss_mape : valeur et dérivée pour un couple (pred, target).
 * @param caller Nom de la fonction publique, pour les erreurs.
 * @param p Prédiction.
 * @param t Cible.
 * @param a Paramètres de la perte (aucun).
 * @param value Reçoit la valeur du terme.
 * @param grad Reçoit sa dérivée par rapport à p.
 * @return true si le couple est valide, false sinon (set_error).
 */
static bool mape_term(const char *caller, double p, double t, const double *a, double *value,
                       double *grad)
{
    (void)a;

    double e = p - t;

    if (t == 0.0){
        set_error("%s: target must not contain 0, the relative error is undefined", caller);
        return false;
    }
    *value = 100.0 * fabs(e) / fabs(t);
    *grad = 100.0 * (double)((e > 0.0) - (e < 0.0)) / fabs(t);
    return true;
}

/**
 * @brief Terme de loss_mspe : valeur et dérivée pour un couple (pred, target).
 * @param caller Nom de la fonction publique, pour les erreurs.
 * @param p Prédiction.
 * @param t Cible.
 * @param a Paramètres de la perte (aucun).
 * @param value Reçoit la valeur du terme.
 * @param grad Reçoit sa dérivée par rapport à p.
 * @return true si le couple est valide, false sinon (set_error).
 */
static bool mspe_term(const char *caller, double p, double t, const double *a, double *value,
                       double *grad)
{
    (void)a;

    double r = (t - p) / t;

    if (t == 0.0){
        set_error("%s: target must not contain 0, the relative error is undefined", caller);
        return false;
    }
    *value = r * r;
    *grad = 2.0 * (p - t) / (t * t);
    return true;
}

/**
 * @brief Erreur absolue en pourcentage : 100 |target - pred| / |target|.
 * @param pred Prédictions.
 * @param target Cibles, de la forme de pred.
 * @param reduction Mode de réduction.
 * @return Un nouveau tenseur (float32 si pred l'est, sinon float64), ou NULL (set_error).
 * @note Une cible nulle est une erreur.
 */
tensor_t *loss_mape(const tensor_t *pred, const tensor_t *target, reduction_t reduction)
{
    return loss_elementwise("loss_mape", pred, target, mape_term, NULL, reduction, false);
}

/**
 * @brief Gradient de loss_mape par rapport à pred.
 * @param pred Prédictions.
 * @param target Cibles, de la forme de pred.
 * @param reduction Mode de réduction.
 * @return Un tenseur de la forme de pred, ou NULL (set_error).
 * @note Dérivée de la valeur réduite : REDUCTION_MEAN divise par le nombre de éléments, REDUCTION_NONE donne celle de la somme des termes.
 */
tensor_t *loss_mape_grad(const tensor_t *pred, const tensor_t *target, reduction_t reduction)
{
    return loss_elementwise("loss_mape_grad", pred, target, mape_term, NULL, reduction, true);
}

/**
 * @brief Erreur quadratique en pourcentage : ((target - pred) / target)².
 * @param pred Prédictions.
 * @param target Cibles, de la forme de pred.
 * @param reduction Mode de réduction.
 * @return Un nouveau tenseur (float32 si pred l'est, sinon float64), ou NULL (set_error).
 * @note Une cible nulle est une erreur.
 */
tensor_t *loss_mspe(const tensor_t *pred, const tensor_t *target, reduction_t reduction)
{
    return loss_elementwise("loss_mspe", pred, target, mspe_term, NULL, reduction, false);
}

/**
 * @brief Gradient de loss_mspe par rapport à pred.
 * @param pred Prédictions.
 * @param target Cibles, de la forme de pred.
 * @param reduction Mode de réduction.
 * @return Un tenseur de la forme de pred, ou NULL (set_error).
 * @note Dérivée de la valeur réduite : REDUCTION_MEAN divise par le nombre de éléments, REDUCTION_NONE donne celle de la somme des termes.
 */
tensor_t *loss_mspe_grad(const tensor_t *pred, const tensor_t *target, reduction_t reduction)
{
    return loss_elementwise("loss_mspe_grad", pred, target, mspe_term, NULL, reduction, true);
}
