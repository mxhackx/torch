/**
 * @file
 * @brief Pertes msle et pinball avec leurs gradients.
 */
#include "main.h"
#include <math.h>

/**
 * @brief Terme de loss_msle : valeur et dérivée pour un couple (pred, target).
 * @param caller Nom de la fonction publique, pour les erreurs.
 * @param p Prédiction.
 * @param t Cible.
 * @param a Paramètres de la perte (aucun).
 * @param value Reçoit la valeur du terme.
 * @param grad Reçoit sa dérivée par rapport à p.
 * @return true si le couple est valide, false sinon (set_error).
 */
static bool msle_term(const char *caller, double p, double t, const double *a, double *value,
                       double *grad)
{
    (void)a;

    double d;

    if (!(p > -1.0) || !(t > -1.0)){
        set_error("%s: pred and target must be greater than -1, got %g and %g", caller, p, t);
        return false;
    }
    d = log1p(t) - log1p(p);
    *value = d * d;
    *grad = -2.0 * d / (1.0 + p);
    return true;
}

/**
 * @brief Terme de loss_pinball : valeur et dérivée pour un couple (pred, target).
 * @param caller Nom de la fonction publique, pour les erreurs.
 * @param p Prédiction.
 * @param t Cible.
 * @param a Paramètres de la perte : q.
 * @param value Reçoit la valeur du terme.
 * @param grad Reçoit sa dérivée par rapport à p.
 * @return true si le couple est valide, false sinon (set_error).
 */
static bool pinball_term(const char *caller, double p, double t, const double *a, double *value,
                       double *grad)
{
    double e = t - p;

    if (!(a[0] >= 0.0 && a[0] <= 1.0)){
        set_error("%s: q must be in [0, 1], got %g", caller, a[0]);
        return false;
    }
    *value = e >= 0.0 ? a[0] * e : (a[0] - 1.0) * e;
    *grad = e >= 0.0 ? -a[0] : 1.0 - a[0];
    return true;
}

/**
 * @brief Erreur quadratique logarithmique : (log(1 + target) - log(1 + pred))².
 * @param pred Prédictions.
 * @param target Cibles, de la forme de pred.
 * @param reduction Mode de réduction.
 * @return Un nouveau tenseur (float32 si pred l'est, sinon float64), ou NULL (set_error).
 * @note pred et target doivent être strictement supérieurs à -1.
 */
tensor_t *loss_msle(const tensor_t *pred, const tensor_t *target, reduction_t reduction)
{
    return loss_elementwise("loss_msle", pred, target, msle_term, NULL, reduction, false);
}

/**
 * @brief Gradient de loss_msle par rapport à pred.
 * @param pred Prédictions.
 * @param target Cibles, de la forme de pred.
 * @param reduction Mode de réduction.
 * @return Un tenseur de la forme de pred, ou NULL (set_error).
 * @note Dérivée de la valeur réduite : REDUCTION_MEAN divise par le nombre de éléments, REDUCTION_NONE donne celle de la somme des termes.
 */
tensor_t *loss_msle_grad(const tensor_t *pred, const tensor_t *target, reduction_t reduction)
{
    return loss_elementwise("loss_msle_grad", pred, target, msle_term, NULL, reduction, true);
}

/**
 * @brief Perte pinball (quantile) : q e si e >= 0, (q - 1) e sinon, avec e = target - pred.
 * @param pred Prédictions.
 * @param target Cibles, de la forme de pred.
 * @param q Quantile visé, dans [0, 1].
 * @param reduction Mode de réduction.
 * @return Un nouveau tenseur (float32 si pred l'est, sinon float64), ou NULL (set_error).
 */
tensor_t *loss_pinball(const tensor_t *pred, const tensor_t *target, double q, reduction_t reduction)
{
    const double a[] = {q};
    return loss_elementwise("loss_pinball", pred, target, pinball_term, a, reduction, false);
}

/**
 * @brief Gradient de loss_pinball par rapport à pred.
 * @param pred Prédictions.
 * @param target Cibles, de la forme de pred.
 * @param q Quantile visé, dans [0, 1].
 * @param reduction Mode de réduction.
 * @return Un tenseur de la forme de pred, ou NULL (set_error).
 * @note Dérivée de la valeur réduite : REDUCTION_MEAN divise par le nombre de éléments, REDUCTION_NONE donne celle de la somme des termes.
 */
tensor_t *loss_pinball_grad(const tensor_t *pred, const tensor_t *target, double q, reduction_t reduction)
{
    const double a[] = {q};
    return loss_elementwise("loss_pinball_grad", pred, target, pinball_term, a, reduction, true);
}
