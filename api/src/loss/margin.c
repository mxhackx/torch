/**
 * @file
 * @brief Pertes hinge et squared_hinge avec leurs gradients.
 */
#include "main.h"
#include <math.h>

/**
 * @brief Terme de loss_hinge : valeur et dérivée pour un couple (pred, target).
 * @param caller Nom de la fonction publique, pour les erreurs.
 * @param p Prédiction.
 * @param t Cible.
 * @param a Paramètres de la perte (aucun).
 * @param value Reçoit la valeur du terme.
 * @param grad Reçoit sa dérivée par rapport à p.
 * @return true si le couple est valide, false sinon (set_error).
 */
static bool hinge_term(const char *caller, double p, double t, const double *a, double *value,
                       double *grad)
{
    (void)a;

    double m = 1.0 - t * p;

    if (!(t >= -1.0 && t <= 1.0)){
        set_error("%s: target must be in [-1, 1], got %g", caller, t);
        return false;
    }
    *value = m > 0.0 ? m : 0.0;
    *grad = m > 0.0 ? -t : 0.0;
    return true;
}

/**
 * @brief Terme de loss_squared_hinge : valeur et dérivée pour un couple (pred, target).
 * @param caller Nom de la fonction publique, pour les erreurs.
 * @param p Prédiction.
 * @param t Cible.
 * @param a Paramètres de la perte (aucun).
 * @param value Reçoit la valeur du terme.
 * @param grad Reçoit sa dérivée par rapport à p.
 * @return true si le couple est valide, false sinon (set_error).
 */
static bool squared_hinge_term(const char *caller, double p, double t, const double *a, double *value,
                       double *grad)
{
    (void)a;

    double m = 1.0 - t * p;

    if (!(t >= -1.0 && t <= 1.0)){
        set_error("%s: target must be in [-1, 1], got %g", caller, t);
        return false;
    }
    *value = m > 0.0 ? m * m : 0.0;
    *grad = m > 0.0 ? -2.0 * t * m : 0.0;
    return true;
}

/**
 * @brief Perte charnière : max(0, 1 - target pred), pour des cibles dans [-1, 1].
 * @param pred Prédictions.
 * @param target Cibles, de la forme de pred.
 * @param reduction Mode de réduction.
 * @return Un nouveau tenseur (float32 si pred l'est, sinon float64), ou NULL (set_error).
 * @note La dérivée à la charnière (marge 0) vaut 0.
 */
tensor_t *loss_hinge(const tensor_t *pred, const tensor_t *target, reduction_t reduction)
{
    return loss_elementwise("loss_hinge", pred, target, hinge_term, NULL, reduction, false);
}

/**
 * @brief Gradient de loss_hinge par rapport à pred.
 * @param pred Prédictions.
 * @param target Cibles, de la forme de pred.
 * @param reduction Mode de réduction.
 * @return Un tenseur de la forme de pred, ou NULL (set_error).
 * @note Dérivée de la valeur réduite : REDUCTION_MEAN divise par le nombre de éléments, REDUCTION_NONE donne celle de la somme des termes.
 */
tensor_t *loss_hinge_grad(const tensor_t *pred, const tensor_t *target, reduction_t reduction)
{
    return loss_elementwise("loss_hinge_grad", pred, target, hinge_term, NULL, reduction, true);
}

/**
 * @brief Perte charnière au carré : max(0, 1 - target pred)².
 * @param pred Prédictions.
 * @param target Cibles, de la forme de pred.
 * @param reduction Mode de réduction.
 * @return Un nouveau tenseur (float32 si pred l'est, sinon float64), ou NULL (set_error).
 */
tensor_t *loss_squared_hinge(const tensor_t *pred, const tensor_t *target, reduction_t reduction)
{
    return loss_elementwise("loss_squared_hinge", pred, target, squared_hinge_term, NULL, reduction, false);
}

/**
 * @brief Gradient de loss_squared_hinge par rapport à pred.
 * @param pred Prédictions.
 * @param target Cibles, de la forme de pred.
 * @param reduction Mode de réduction.
 * @return Un tenseur de la forme de pred, ou NULL (set_error).
 * @note Dérivée de la valeur réduite : REDUCTION_MEAN divise par le nombre de éléments, REDUCTION_NONE donne celle de la somme des termes.
 */
tensor_t *loss_squared_hinge_grad(const tensor_t *pred, const tensor_t *target, reduction_t reduction)
{
    return loss_elementwise("loss_squared_hinge_grad", pred, target, squared_hinge_term, NULL, reduction, true);
}
