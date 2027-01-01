/**
 * @file
 * @brief Moteur des pertes élément par élément.
 */
#include "main.h"

/**
 * @brief Vérifie deux tenseurs et les copie en float64 contigu.
 * @param caller Nom de la fonction appelante, pour l'erreur.
 * @param pred Premier tenseur.
 * @param target Second tenseur.
 * @param p Reçoit la copie de pred (à libérer), NULL en cas d'échec.
 * @param t Reçoit la copie de target (à libérer), NULL en cas d'échec.
 * @return true en cas de succès, false sinon (set_error).
 */
bool loss_load_pair(const char *caller, const tensor_t *pred, const tensor_t *target,
                    tensor_t **p, tensor_t **t)
{
    *p = NULL;
    *t = NULL;
    if (!loss_check_pair(caller, pred, target))
        return false;
    *p = tensor_cast(pred, DT_FLOAT64);
    *t = tensor_cast(target, DT_FLOAT64);
    if (*p && *t)
        return true;
    tensor_release(*p);
    tensor_release(*t);
    *p = NULL;
    *t = NULL;
    return false;
}

/**
 * @brief Calcule les n termes d'une perte, ou leurs dérivées.
 * @param caller Nom de la fonction publique, pour les erreurs.
 * @param n Nombre d'éléments.
 * @param pred Prédictions, n valeurs.
 * @param target Cibles, n valeurs.
 * @param fn Terme de la perte.
 * @param params Paramètres de la perte, NULL s'il n'y en a pas.
 * @param want_grad true pour les dérivées, false pour les valeurs.
 * @param out Reçoit les n résultats.
 * @return true si tous les couples sont valides, false sinon (set_error).
 */
bool loss_fill_terms(const char *caller, size_t n, const double *pred, const double *target,
                     loss_term_fn fn, const double *params, bool want_grad, double *out)
{
    double value;
    double grad;

    for (size_t i = 0; i < n; i++){
        if (!fn(caller, pred[i], target[i], params, &value, &grad))
            return false;
        out[i] = want_grad ? grad : value;
    }
    return true;
}

/**
 * @brief Construit le résultat d'une perte élément par élément.
 * @param pred Prédictions d'origine : donnent la forme et le dtype.
 * @param buf Les n termes (ou dérivées) ; modifié.
 * @param n Nombre d'éléments.
 * @param reduction Mode de réduction.
 * @param want_grad true si buf contient des dérivées.
 * @return Le résultat, ou NULL (set_error).
 * @note Un gradient est multiplié par 1/n pour REDUCTION_MEAN. Une valeur donne
 * un tenseur de la forme de pred (REDUCTION_NONE) ou un scalaire.
 */
tensor_t *loss_finish(const tensor_t *pred, double *buf, size_t n, reduction_t reduction,
                      bool want_grad)
{
    double scale;
    double scalar;

    if (want_grad){
        scale = loss_scale(reduction, n);
        for (size_t i = 0; i < n; i++)
            buf[i] *= scale;
        return loss_make(tensor_dtype(pred), tensor_ndim(pred), tensor_shape(pred), buf);
    }
    if (reduction == REDUCTION_NONE)
        return loss_make(tensor_dtype(pred), tensor_ndim(pred), tensor_shape(pred), buf);
    scalar = loss_fold(buf, n, reduction);
    return loss_make(tensor_dtype(pred), 0, NULL, &scalar);
}

/**
 * @brief Calcule une perte élément par élément, ou son gradient.
 * @param caller Nom de la fonction publique, pour les erreurs.
 * @param pred Prédictions.
 * @param target Cibles, de la forme de pred.
 * @param fn Terme de la perte.
 * @param params Paramètres de la perte, NULL s'il n'y en a pas.
 * @param reduction Mode de réduction.
 * @param want_grad true pour le gradient, false pour la valeur.
 * @return Un nouveau tenseur, ou NULL (set_error).
 */
tensor_t *loss_elementwise(const char *caller, const tensor_t *pred, const tensor_t *target,
                           loss_term_fn fn, const double *params, reduction_t reduction,
                           bool want_grad)
{
    tensor_t *p;
    tensor_t *t;
    tensor_t *out = NULL;
    double *buf;
    size_t n;

    if (!loss_check_reduction(caller, reduction) || !loss_load_pair(caller, pred, target, &p, &t))
        return NULL;
    n = tensor_numel(pred);
    buf = malloc(n * sizeof(*buf));
    if (!buf)
        set_error("%s: allocation of %zu values failed", caller, n);
    else if (loss_fill_terms(caller, n, tensor_data(p), tensor_data(t), fn, params, want_grad, buf))
        out = loss_finish(pred, buf, n, reduction, want_grad);
    free(buf);
    tensor_release(p);
    tensor_release(t);
    return out;
}
