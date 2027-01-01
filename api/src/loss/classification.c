/**
 * @file
 * @brief Pertes exponential et focal avec leurs gradients.
 */
#include "main.h"
#include <math.h>

/**
 * @brief Terme de loss_exponential : valeur et dérivée pour un couple (pred, target).
 * @param caller Nom de la fonction publique, pour les erreurs.
 * @param p Prédiction.
 * @param t Cible.
 * @param a Paramètres de la perte (aucun).
 * @param value Reçoit la valeur du terme.
 * @param grad Reçoit sa dérivée par rapport à p.
 * @return true si le couple est valide, false sinon (set_error).
 */
static bool exponential_term(const char *caller, double p, double t, const double *a, double *value,
                       double *grad)
{
    (void)caller;
    (void)a;

    *value = exp(-t * p);
    *grad = -t * *value;
    return true;
}

/**
 * @brief Terme de loss_focal : valeur et dérivée pour un couple (pred, target).
 * @param caller Nom de la fonction publique, pour les erreurs.
 * @param p Prédiction.
 * @param t Cible.
 * @param a Paramètres de la perte : alpha, gamma.
 * @param value Reçoit la valeur du terme.
 * @param grad Reçoit sa dérivée par rapport à p.
 * @return true si le couple est valide, false sinon (set_error).
 */
static bool focal_term(const char *caller, double p, double t, const double *a, double *value,
                       double *grad)
{
    double pt = t == 1.0 ? p : 1.0 - p;
    double at = t == 1.0 ? a[0] : 1.0 - a[0];
    double clamped = pt < 1e-12 ? 1e-12 : pt;
    double dpt = 0.0;

    if (!(a[0] >= 0.0 && a[0] <= 1.0) || !(a[1] >= 0.0) || !isfinite(a[1])){
        set_error("%s: alpha must be in [0, 1] and gamma finite and not negative, got %g and %g", caller, a[0], a[1]);
        return false;
    }
    if ((t != 0.0 && t != 1.0) || !isfinite(p) || p < 0.0 || p > 1.0){
        set_error("%s: target must be 0 or 1 and pred in [0, 1], got %g and %g", caller, t, p);
        return false;
    }
    *value = -at * pow(1.0 - clamped, a[1]) * log(clamped);
    if (pt >= 1e-12 && pt < 1.0)
        dpt = at * a[1] * pow(1.0 - pt, a[1] - 1.0) * log(pt) - at * pow(1.0 - pt, a[1]) / pt;
    else if (pt >= 1.0)
        dpt = -at * pow(0.0, a[1]) / pt;
    *grad = t == 1.0 ? dpt : -dpt;
    return true;
}

/**
 * @brief Perte exponentielle : exp(-target pred).
 * @param pred Prédictions.
 * @param target Cibles, de la forme de pred.
 * @param reduction Mode de réduction.
 * @return Un nouveau tenseur (float32 si pred l'est, sinon float64), ou NULL (set_error).
 * @note Déborde en inf pour un grand score de signe opposé à la cible.
 */
tensor_t *loss_exponential(const tensor_t *pred, const tensor_t *target, reduction_t reduction)
{
    return loss_elementwise("loss_exponential", pred, target, exponential_term, NULL, reduction, false);
}

/**
 * @brief Gradient de loss_exponential par rapport à pred.
 * @param pred Prédictions.
 * @param target Cibles, de la forme de pred.
 * @param reduction Mode de réduction.
 * @return Un tenseur de la forme de pred, ou NULL (set_error).
 * @note Dérivée de la valeur réduite : REDUCTION_MEAN divise par le nombre de éléments, REDUCTION_NONE donne celle de la somme des termes.
 */
tensor_t *loss_exponential_grad(const tensor_t *pred, const tensor_t *target, reduction_t reduction)
{
    return loss_elementwise("loss_exponential_grad", pred, target, exponential_term, NULL, reduction, true);
}

/**
 * @brief Perte focale binaire sur des probabilités : -alpha_t (1 - p_t)^gamma log(p_t).
 * @param pred Prédictions.
 * @param target Cibles, de la forme de pred.
 * @param alpha Poids de la classe positive, dans [0, 1].
 * @param gamma Exposant de focalisation, positif ou nul.
 * @param reduction Mode de réduction.
 * @return Un nouveau tenseur (float32 si pred l'est, sinon float64), ou NULL (set_error).
 * @note pred est borné à 1e-12 avant le log ; le gradient est nul sous ce seuil.
 */
tensor_t *loss_focal(const tensor_t *pred, const tensor_t *target, double alpha, double gamma, reduction_t reduction)
{
    const double a[] = {alpha, gamma};
    return loss_elementwise("loss_focal", pred, target, focal_term, a, reduction, false);
}

/**
 * @brief Gradient de loss_focal par rapport à pred.
 * @param pred Prédictions.
 * @param target Cibles, de la forme de pred.
 * @param alpha Poids de la classe positive, dans [0, 1].
 * @param gamma Exposant de focalisation, positif ou nul.
 * @param reduction Mode de réduction.
 * @return Un tenseur de la forme de pred, ou NULL (set_error).
 * @note Dérivée de la valeur réduite : REDUCTION_MEAN divise par le nombre de éléments, REDUCTION_NONE donne celle de la somme des termes.
 */
tensor_t *loss_focal_grad(const tensor_t *pred, const tensor_t *target, double alpha, double gamma, reduction_t reduction)
{
    const double a[] = {alpha, gamma};
    return loss_elementwise("loss_focal_grad", pred, target, focal_term, a, reduction, true);
}
