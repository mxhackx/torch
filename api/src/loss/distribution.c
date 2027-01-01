/**
 * @file
 * @brief Pertes kl_div et cce avec leurs gradients.
 */
#include "main.h"
#include <math.h>

/**
 * @brief Terme de loss_kl_div : valeur et dérivée pour un couple (pred, target).
 * @param caller Nom de la fonction publique, pour les erreurs.
 * @param p Prédiction.
 * @param t Cible.
 * @param a Paramètres de la perte (aucun).
 * @param value Reçoit la valeur du terme.
 * @param grad Reçoit sa dérivée par rapport à p.
 * @return true si le couple est valide, false sinon (set_error).
 */
static bool kl_div_term(const char *caller, double p, double t, const double *a, double *value,
                       double *grad)
{
    (void)a;

    if (!(t >= 0.0 && t <= 1.0) || !(p > 0.0 && p <= 1.0)){
        set_error("%s: target must be in [0, 1] and pred in (0, 1], got %g and %g", caller, t, p);
        return false;
    }
    *value = t > 0.0 ? t * log(t / p) : 0.0;
    *grad = t > 0.0 ? -t / p : 0.0;
    return true;
}

/**
 * @brief Terme de loss_cce : valeur et dérivée pour un couple (pred, target).
 * @param caller Nom de la fonction publique, pour les erreurs.
 * @param p Prédiction.
 * @param t Cible.
 * @param a Paramètres de la perte (aucun).
 * @param value Reçoit la valeur du terme.
 * @param grad Reçoit sa dérivée par rapport à p.
 * @return true si le couple est valide, false sinon (set_error).
 */
static bool cce_term(const char *caller, double p, double t, const double *a, double *value,
                       double *grad)
{
    (void)a;

    if (t != 0.0 && !(p > 0.0 && isfinite(p))){
        set_error("%s: pred must be positive where target is not 0, got %g", caller, p);
        return false;
    }
    *value = t != 0.0 ? -t * log(p) : 0.0;
    *grad = t != 0.0 ? -t / p : 0.0;
    return true;
}

/**
 * @brief Divergence de Kullback-Leibler : somme de target log(target / pred) sur chaque ligne.
 * @param pred Prédictions (la dernière dimension est celle des classes).
 * @param target Cibles, de la forme de pred.
 * @param reduction Mode de réduction des lignes.
 * @return Un nouveau tenseur (float32 si pred l'est, sinon float64), ou NULL (set_error).
 * @note La dernière dimension est celle des classes. Les lignes ne sont pas vérifiées de somme 1.
 */
tensor_t *loss_kl_div(const tensor_t *pred, const tensor_t *target, reduction_t reduction)
{
    return loss_rowwise("loss_kl_div", pred, target, kl_div_term, NULL, reduction, false);
}

/**
 * @brief Gradient de loss_kl_div par rapport à pred.
 * @param pred Prédictions (la dernière dimension est celle des classes).
 * @param target Cibles, de la forme de pred.
 * @param reduction Mode de réduction des lignes.
 * @return Un tenseur de la forme de pred, ou NULL (set_error).
 * @note Dérivée de la valeur réduite : REDUCTION_MEAN divise par le nombre de lignes, REDUCTION_NONE donne celle de la somme des termes.
 */
tensor_t *loss_kl_div_grad(const tensor_t *pred, const tensor_t *target, reduction_t reduction)
{
    return loss_rowwise("loss_kl_div_grad", pred, target, kl_div_term, NULL, reduction, true);
}

/**
 * @brief Entropie croisée catégorielle : somme de -target log(pred) sur chaque ligne.
 * @param pred Prédictions (la dernière dimension est celle des classes).
 * @param target Cibles, de la forme de pred.
 * @param reduction Mode de réduction des lignes.
 * @return Un nouveau tenseur (float32 si pred l'est, sinon float64), ou NULL (set_error).
 * @note La dernière dimension est celle des classes (cible en one-hot ou en distribution).
 */
tensor_t *loss_cce(const tensor_t *pred, const tensor_t *target, reduction_t reduction)
{
    return loss_rowwise("loss_cce", pred, target, cce_term, NULL, reduction, false);
}

/**
 * @brief Gradient de loss_cce par rapport à pred.
 * @param pred Prédictions (la dernière dimension est celle des classes).
 * @param target Cibles, de la forme de pred.
 * @param reduction Mode de réduction des lignes.
 * @return Un tenseur de la forme de pred, ou NULL (set_error).
 * @note Dérivée de la valeur réduite : REDUCTION_MEAN divise par le nombre de lignes, REDUCTION_NONE donne celle de la somme des termes.
 */
tensor_t *loss_cce_grad(const tensor_t *pred, const tensor_t *target, reduction_t reduction)
{
    return loss_rowwise("loss_cce_grad", pred, target, cce_term, NULL, reduction, true);
}
