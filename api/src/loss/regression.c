/**
 * @file
 * @brief Pertes mse et mae avec leurs gradients.
 */
#include "main.h"
#include <math.h>

/**
 * @brief Terme de loss_mse : valeur et dérivée pour un couple (pred, target).
 * @param caller Nom de la fonction publique, pour les erreurs.
 * @param p Prédiction.
 * @param t Cible.
 * @param a Paramètres de la perte (aucun).
 * @param value Reçoit la valeur du terme.
 * @param grad Reçoit sa dérivée par rapport à p.
 * @return true si le couple est valide, false sinon (set_error).
 */
static bool mse_term(const char *caller, double p, double t, const double *a, double *value,
                       double *grad)
{
    (void)caller;
    (void)a;

    double e = p - t;

    *value = e * e;
    *grad = 2.0 * e;
    return true;
}

/**
 * @brief Terme de loss_mae : valeur et dérivée pour un couple (pred, target).
 * @param caller Nom de la fonction publique, pour les erreurs.
 * @param p Prédiction.
 * @param t Cible.
 * @param a Paramètres de la perte (aucun).
 * @param value Reçoit la valeur du terme.
 * @param grad Reçoit sa dérivée par rapport à p.
 * @return true si le couple est valide, false sinon (set_error).
 */
static bool mae_term(const char *caller, double p, double t, const double *a, double *value,
                       double *grad)
{
    (void)caller;
    (void)a;

    double e = p - t;

    *value = fabs(e);
    *grad = (double)((e > 0.0) - (e < 0.0));
    return true;
}

/**
 * @brief Erreur quadratique (pred - target)².
 * @param pred Prédictions.
 * @param target Cibles, de la forme de pred.
 * @param reduction Mode de réduction.
 * @return Un nouveau tenseur (float32 si pred l'est, sinon float64), ou NULL (set_error).
 */
tensor_t *loss_mse(const tensor_t *pred, const tensor_t *target, reduction_t reduction)
{
    return loss_elementwise("loss_mse", pred, target, mse_term, NULL, reduction, false);
}

/**
 * @brief Gradient de loss_mse par rapport à pred.
 * @param pred Prédictions.
 * @param target Cibles, de la forme de pred.
 * @param reduction Mode de réduction.
 * @return Un tenseur de la forme de pred, ou NULL (set_error).
 * @note Dérivée de la valeur réduite : REDUCTION_MEAN divise par le nombre de éléments, REDUCTION_NONE donne celle de la somme des termes.
 */
tensor_t *loss_mse_grad(const tensor_t *pred, const tensor_t *target, reduction_t reduction)
{
    return loss_elementwise("loss_mse_grad", pred, target, mse_term, NULL, reduction, true);
}

/**
 * @brief Erreur absolue |pred - target|.
 * @param pred Prédictions.
 * @param target Cibles, de la forme de pred.
 * @param reduction Mode de réduction.
 * @return Un nouveau tenseur (float32 si pred l'est, sinon float64), ou NULL (set_error).
 * @note La dérivée en 0 vaut 0.
 */
tensor_t *loss_mae(const tensor_t *pred, const tensor_t *target, reduction_t reduction)
{
    return loss_elementwise("loss_mae", pred, target, mae_term, NULL, reduction, false);
}

/**
 * @brief Gradient de loss_mae par rapport à pred.
 * @param pred Prédictions.
 * @param target Cibles, de la forme de pred.
 * @param reduction Mode de réduction.
 * @return Un tenseur de la forme de pred, ou NULL (set_error).
 * @note Dérivée de la valeur réduite : REDUCTION_MEAN divise par le nombre de éléments, REDUCTION_NONE donne celle de la somme des termes.
 */
tensor_t *loss_mae_grad(const tensor_t *pred, const tensor_t *target, reduction_t reduction)
{
    return loss_elementwise("loss_mae_grad", pred, target, mae_term, NULL, reduction, true);
}
