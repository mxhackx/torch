/**
 * @file
 * @brief Moteur des pertes sommées par ligne (dernière dimension) puis réduites.
 */
#include "main.h"

/**
 * @brief Construit le résultat d'une perte par ligne.
 * @param pred Prédictions d'origine : donnent la forme et le dtype.
 * @param buf Les n termes (ou dérivées) ; modifié.
 * @param classes Taille de la dernière dimension.
 * @param reduction Mode de réduction des lignes.
 * @param want_grad true si buf contient des dérivées.
 * @return Le résultat, ou NULL (set_error).
 * @note Une valeur somme d'abord chaque ligne : REDUCTION_NONE donne un tenseur
 * sans la dernière dimension (un scalaire pour un vecteur).
 */
static tensor_t *rows_finish(const tensor_t *pred, double *buf, size_t classes,
                             reduction_t reduction, bool want_grad)
{
    size_t n = tensor_numel(pred);
    size_t rows = n / classes;
    double scalar;

    if (want_grad){
        scalar = loss_scale(reduction, rows);
        for (size_t i = 0; i < n; i++)
            buf[i] *= scalar;
        return loss_make(tensor_dtype(pred), tensor_ndim(pred), tensor_shape(pred), buf);
    }
    for (size_t r = 0; r < rows; r++){
        scalar = 0.0;
        for (size_t c = 0; c < classes; c++)
            scalar += buf[r * classes + c];
        buf[r] = scalar;
    }
    if (reduction == REDUCTION_NONE)
        return loss_make(tensor_dtype(pred), tensor_ndim(pred) - 1, tensor_shape(pred), buf);
    scalar = loss_fold(buf, rows, reduction);
    return loss_make(tensor_dtype(pred), 0, NULL, &scalar);
}

/**
 * @brief Calcule une perte sommée par ligne, ou son gradient.
 * @param caller Nom de la fonction publique, pour les erreurs.
 * @param pred Prédictions, la dernière dimension est celle des classes.
 * @param target Cibles, de la forme de pred.
 * @param fn Terme de la perte, calculé pour chaque élément.
 * @param params Paramètres de la perte, NULL s'il n'y en a pas.
 * @param reduction Mode de réduction des lignes.
 * @param want_grad true pour le gradient, false pour la valeur.
 * @return Un nouveau tenseur, ou NULL (set_error).
 * @note Un vecteur est une seule ligne : le résultat est alors un scalaire.
 */
tensor_t *loss_rowwise(const char *caller, const tensor_t *pred, const tensor_t *target,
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
        out = rows_finish(pred, buf, tensor_shape(pred)[tensor_ndim(pred) - 1], reduction, want_grad);
    free(buf);
    tensor_release(p);
    tensor_release(t);
    return out;
}
