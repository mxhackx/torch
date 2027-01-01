/**
 * @file
 * @brief Pertes huber et smooth_l1 avec leurs gradients.
 */
#include "main.h"
#include <math.h>

/**
 * @brief Terme de loss_huber : valeur et dérivée pour un couple (pred, target).
 * @param caller Nom de la fonction publique, pour les erreurs.
 * @param p Prédiction.
 * @param t Cible.
 * @param a Paramètres de la perte : delta.
 * @param value Reçoit la valeur du terme.
 * @param grad Reçoit sa dérivée par rapport à p.
 * @return true si le couple est valide, false sinon (set_error).
 */
static bool huber_term(const char *caller, double p, double t, const double *a, double *value,
                       double *grad)
{
    double e = p - t;
    double ae = fabs(e);

    if (!(a[0] > 0.0) || !isfinite(a[0])){
        set_error("%s: delta must be positive and finite, got %g", caller, a[0]);
        return false;
    }
    *value = ae <= a[0] ? 0.5 * e * e : a[0] * (ae - 0.5 * a[0]);
    *grad = ae <= a[0] ? e : a[0] * (double)((e > 0.0) - (e < 0.0));
    return true;
}

/**
 * @brief Terme de loss_smooth_l1 : valeur et dérivée pour un couple (pred, target).
 * @param caller Nom de la fonction publique, pour les erreurs.
 * @param p Prédiction.
 * @param t Cible.
 * @param a Paramètres de la perte : beta.
 * @param value Reçoit la valeur du terme.
 * @param grad Reçoit sa dérivée par rapport à p.
 * @return true si le couple est valide, false sinon (set_error).
 */
static bool smooth_l1_term(const char *caller, double p, double t, const double *a, double *value,
                       double *grad)
{
    double e = p - t;
    double ae = fabs(e);

    if (!(a[0] >= 0.0) || !isfinite(a[0])){
        set_error("%s: beta must be positive or zero and finite, got %g", caller, a[0]);
        return false;
    }
    *value = ae < a[0] ? 0.5 * e * e / a[0] : ae - 0.5 * a[0];
    *grad = ae < a[0] ? e / a[0] : (double)((e > 0.0) - (e < 0.0));
    return true;
}

/**
 * @brief Perte de Huber : quadratique près de la cible, linéaire au-delà de delta.
 * @param pred Prédictions.
 * @param target Cibles, de la forme de pred.
 * @param delta Seuil entre la zone quadratique et la zone linéaire, strictement positif.
 * @param reduction Mode de réduction.
 * @return Un nouveau tenseur (float32 si pred l'est, sinon float64), ou NULL (set_error).
 */
tensor_t *loss_huber(const tensor_t *pred, const tensor_t *target, double delta, reduction_t reduction)
{
    const double a[] = {delta};
    return loss_elementwise("loss_huber", pred, target, huber_term, a, reduction, false);
}

/**
 * @brief Gradient de loss_huber par rapport à pred.
 * @param pred Prédictions.
 * @param target Cibles, de la forme de pred.
 * @param delta Seuil entre la zone quadratique et la zone linéaire, strictement positif.
 * @param reduction Mode de réduction.
 * @return Un tenseur de la forme de pred, ou NULL (set_error).
 * @note Dérivée de la valeur réduite : REDUCTION_MEAN divise par le nombre de éléments, REDUCTION_NONE donne celle de la somme des termes.
 */
tensor_t *loss_huber_grad(const tensor_t *pred, const tensor_t *target, double delta, reduction_t reduction)
{
    const double a[] = {delta};
    return loss_elementwise("loss_huber_grad", pred, target, huber_term, a, reduction, true);
}

/**
 * @brief Perte L1 lissée : quadratique sous beta, linéaire au-delà.
 * @param pred Prédictions.
 * @param target Cibles, de la forme de pred.
 * @param beta Seuil de la zone quadratique, positif ou nul (0 donne la perte L1).
 * @param reduction Mode de réduction.
 * @return Un nouveau tenseur (float32 si pred l'est, sinon float64), ou NULL (set_error).
 */
tensor_t *loss_smooth_l1(const tensor_t *pred, const tensor_t *target, double beta, reduction_t reduction)
{
    const double a[] = {beta};
    return loss_elementwise("loss_smooth_l1", pred, target, smooth_l1_term, a, reduction, false);
}

/**
 * @brief Gradient de loss_smooth_l1 par rapport à pred.
 * @param pred Prédictions.
 * @param target Cibles, de la forme de pred.
 * @param beta Seuil de la zone quadratique, positif ou nul (0 donne la perte L1).
 * @param reduction Mode de réduction.
 * @return Un tenseur de la forme de pred, ou NULL (set_error).
 * @note Dérivée de la valeur réduite : REDUCTION_MEAN divise par le nombre de éléments, REDUCTION_NONE donne celle de la somme des termes.
 */
tensor_t *loss_smooth_l1_grad(const tensor_t *pred, const tensor_t *target, double beta, reduction_t reduction)
{
    const double a[] = {beta};
    return loss_elementwise("loss_smooth_l1_grad", pred, target, smooth_l1_term, a, reduction, true);
}
