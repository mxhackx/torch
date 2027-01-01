/**
 * @file
 * @brief Pertes bce et bce_with_logits avec leurs gradients.
 */
#include "main.h"
#include <math.h>

/**
 * @brief Terme de loss_bce : valeur et dérivée pour un couple (pred, target).
 * @param caller Nom de la fonction publique, pour les erreurs.
 * @param p Prédiction.
 * @param t Cible.
 * @param a Paramètres de la perte (aucun).
 * @param value Reçoit la valeur du terme.
 * @param grad Reçoit sa dérivée par rapport à p.
 * @return true si le couple est valide, false sinon (set_error).
 */
static bool bce_term(const char *caller, double p, double t, const double *a, double *value,
                       double *grad)
{
    (void)a;

    double pc = p < 1e-12 ? 1e-12 : (p > 1.0 - 1e-12 ? 1.0 - 1e-12 : p);

    if (!isfinite(p) || p < 0.0 || p > 1.0 || !(t >= 0.0 && t <= 1.0)){
        set_error("%s: pred and target must be in [0, 1], got %g and %g", caller, p, t);
        return false;
    }
    *value = -(t * log(pc) + (1.0 - t) * log(1.0 - pc));
    *grad = pc == p ? (pc - t) / (pc * (1.0 - pc)) : 0.0;
    return true;
}

/**
 * @brief Terme de loss_bce_with_logits : valeur et dérivée pour un couple (pred, target).
 * @param caller Nom de la fonction publique, pour les erreurs.
 * @param p Prédiction.
 * @param t Cible.
 * @param a Paramètres de la perte (aucun).
 * @param value Reçoit la valeur du terme.
 * @param grad Reçoit sa dérivée par rapport à p.
 * @return true si le couple est valide, false sinon (set_error).
 */
static bool bce_with_logits_term(const char *caller, double p, double t, const double *a, double *value,
                       double *grad)
{
    (void)a;

    if (!isfinite(p) || !(t >= 0.0 && t <= 1.0)){
        set_error("%s: pred must be finite and target in [0, 1], got %g and %g", caller, p, t);
        return false;
    }
    *value = (p > 0.0 ? p : 0.0) - p * t + log1p(exp(-fabs(p)));
    *grad = (p >= 0.0 ? 1.0 / (1.0 + exp(-p)) : exp(p) / (1.0 + exp(p))) - t;
    return true;
}

/**
 * @brief Entropie croisée binaire sur des probabilités.
 * @param pred Prédictions.
 * @param target Cibles, de la forme de pred.
 * @param reduction Mode de réduction.
 * @return Un nouveau tenseur (float32 si pred l'est, sinon float64), ou NULL (set_error).
 * @note pred est borné à [1e-12, 1 - 1e-12] avant le log ; le gradient est nul hors de cet intervalle.
 */
tensor_t *loss_bce(const tensor_t *pred, const tensor_t *target, reduction_t reduction)
{
    return loss_elementwise("loss_bce", pred, target, bce_term, NULL, reduction, false);
}

/**
 * @brief Gradient de loss_bce par rapport à pred.
 * @param pred Prédictions.
 * @param target Cibles, de la forme de pred.
 * @param reduction Mode de réduction.
 * @return Un tenseur de la forme de pred, ou NULL (set_error).
 * @note Dérivée de la valeur réduite : REDUCTION_MEAN divise par le nombre de éléments, REDUCTION_NONE donne celle de la somme des termes.
 */
tensor_t *loss_bce_grad(const tensor_t *pred, const tensor_t *target, reduction_t reduction)
{
    return loss_elementwise("loss_bce_grad", pred, target, bce_term, NULL, reduction, true);
}

/**
 * @brief Entropie croisée binaire sur des scores bruts (logits), stable.
 * @param pred Prédictions.
 * @param target Cibles, de la forme de pred.
 * @param reduction Mode de réduction.
 * @return Un nouveau tenseur (float32 si pred l'est, sinon float64), ou NULL (set_error).
 * @note Plus stable que sigmoid puis bce : le gradient vaut sigmoid(pred) - target.
 */
tensor_t *loss_bce_with_logits(const tensor_t *pred, const tensor_t *target, reduction_t reduction)
{
    return loss_elementwise("loss_bce_with_logits", pred, target, bce_with_logits_term, NULL, reduction, false);
}

/**
 * @brief Gradient de loss_bce_with_logits par rapport à pred.
 * @param pred Prédictions.
 * @param target Cibles, de la forme de pred.
 * @param reduction Mode de réduction.
 * @return Un tenseur de la forme de pred, ou NULL (set_error).
 * @note Dérivée de la valeur réduite : REDUCTION_MEAN divise par le nombre de éléments, REDUCTION_NONE donne celle de la somme des termes.
 */
tensor_t *loss_bce_with_logits_grad(const tensor_t *pred, const tensor_t *target, reduction_t reduction)
{
    return loss_elementwise("loss_bce_with_logits_grad", pred, target, bce_with_logits_term, NULL, reduction, true);
}
