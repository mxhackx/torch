/**
 * @file
 * @brief Pertes sur un vecteur entier : Dice et Wasserstein.
 */
#include "main.h"
#include <math.h>

/**
 * @brief Vérifie que n valeurs sont des nombres finis dans [0, 1].
 * @param caller Nom de la fonction publique, pour les erreurs.
 * @param what Nom des valeurs, pour l'erreur.
 * @param v Les valeurs.
 * @param n Leur nombre.
 * @return true si toutes conviennent, false sinon (set_error).
 */
static bool check_range(const char *caller, const char *what, const double *v, size_t n)
{
    for (size_t i = 0; i < n; i++){
        if (!isfinite(v[i]) || v[i] < 0.0 || v[i] > 1.0){
            set_error("%s: %s must be finite numbers in [0, 1], got %g", caller, what, v[i]);
            return false;
        }
    }
    return true;
}

/**
 * @brief Vérifie que n valeurs sont finies.
 * @param caller Nom de la fonction publique, pour les erreurs.
 * @param v Les valeurs.
 * @param n Leur nombre.
 * @return true si toutes sont finies, false sinon (set_error).
 */
static bool check_finite(const char *caller, const double *v, size_t n)
{
    for (size_t i = 0; i < n; i++){
        if (!isfinite(v[i])){
            set_error("%s: critic scores must be finite, got %g", caller, v[i]);
            return false;
        }
    }
    return true;
}

/**
 * @brief Calcule la perte de Dice ou son gradient.
 * @param caller Nom de la fonction publique, pour les erreurs.
 * @param pred Prédictions dans [0, 1].
 * @param target Cibles dans [0, 1].
 * @param epsilon Lissage, strictement positif.
 * @param want_grad true pour le gradient, false pour la valeur.
 * @return Un nouveau tenseur, ou NULL (set_error).
 */
static tensor_t *dice(const char *caller, const tensor_t *pred, const tensor_t *target,
                      double epsilon, bool want_grad)
{
    tensor_t *p;
    tensor_t *t;
    tensor_t *out = NULL;
    const double *pd;
    const double *td;
    double inter = 0.0;
    double total = 0.0;
    double value;
    double *grad;
    size_t n;

    if (!(epsilon > 0.0) || !isfinite(epsilon)){
        set_error("%s: epsilon must be positive and finite, got %g", caller, epsilon);
        return NULL;
    }
    if (!loss_load_pair(caller, pred, target, &p, &t))
        return NULL;
    n = tensor_numel(pred);
    pd = tensor_data(p);
    td = tensor_data(t);
    grad = malloc(n * sizeof(*grad));
    if (!grad)
        set_error("%s: allocation of %zu values failed", caller, n);
    else if (check_range(caller, "pred", pd, n) && check_range(caller, "target", td, n)){
        for (size_t i = 0; i < n; i++){
            inter += pd[i] * td[i];
            total += pd[i] + td[i];
        }
        for (size_t i = 0; i < n; i++)
            grad[i] = -(2.0 * td[i] * (total + epsilon) - (2.0 * inter + epsilon))
                      / ((total + epsilon) * (total + epsilon));
        value = 1.0 - (2.0 * inter + epsilon) / (total + epsilon);
        out = want_grad ? loss_make(tensor_dtype(pred), tensor_ndim(pred), tensor_shape(pred), grad)
                        : loss_make(tensor_dtype(pred), 0, NULL, &value);
    }
    free(grad);
    tensor_release(p);
    tensor_release(t);
    return out;
}

/**
 * @brief Calcule la perte de Wasserstein ou son gradient.
 * @param caller Nom de la fonction publique, pour les erreurs.
 * @param pred Scores du critique sur les échantillons générés.
 * @param target Scores du critique sur les échantillons réels.
 * @param want_grad true pour le gradient, false pour la valeur.
 * @return Un nouveau tenseur, ou NULL (set_error).
 */
static tensor_t *wasserstein(const char *caller, const tensor_t *pred, const tensor_t *target,
                             bool want_grad)
{
    tensor_t *p;
    tensor_t *t;
    tensor_t *out = NULL;
    double *grad = NULL;
    double value = 0.0;
    size_t n;

    if (!loss_load_pair(caller, pred, target, &p, &t))
        return NULL;
    n = tensor_numel(pred);
    if (check_finite(caller, tensor_data(p), n) && check_finite(caller, tensor_data(t), n)){
        for (size_t i = 0; i < n; i++)
            value += (((double *)tensor_data(t))[i] - ((double *)tensor_data(p))[i]) / (double)n;
        grad = want_grad ? malloc(n * sizeof(*grad)) : NULL;
        for (size_t i = 0; grad && i < n; i++)
            grad[i] = -1.0 / (double)n;
        if (want_grad && !grad)
            set_error("%s: allocation of %zu values failed", caller, n);
        else
            out = want_grad ? loss_make(tensor_dtype(pred), tensor_ndim(pred), tensor_shape(pred), grad)
                            : loss_make(tensor_dtype(pred), 0, NULL, &value);
    }
    free(grad);
    tensor_release(p);
    tensor_release(t);
    return out;
}

/**
 * @brief Perte de Dice : 1 - (2 I + epsilon) / (somme des deux + epsilon).
 * @param pred Prédictions dans [0, 1], tout le tenseur est un seul vecteur.
 * @param target Cibles dans [0, 1], de la forme de pred.
 * @param epsilon Lissage, strictement positif (1e-7 est courant).
 * @return Un scalaire, ou NULL (set_error).
 */
tensor_t *loss_dice(const tensor_t *pred, const tensor_t *target, double epsilon)
{
    return dice("loss_dice", pred, target, epsilon, false);
}

/**
 * @brief Gradient de loss_dice par rapport à pred.
 * @param pred Prédictions dans [0, 1].
 * @param target Cibles dans [0, 1].
 * @param epsilon Lissage, strictement positif.
 * @return Un tenseur de la forme de pred, ou NULL (set_error).
 */
tensor_t *loss_dice_grad(const tensor_t *pred, const tensor_t *target, double epsilon)
{
    return dice("loss_dice_grad", pred, target, epsilon, true);
}

/**
 * @brief Perte de Wasserstein : moyenne de target moins moyenne de pred.
 * @param pred Scores du critique sur les échantillons générés.
 * @param target Scores du critique sur les échantillons réels, de la forme de pred.
 * @return Un scalaire, ou NULL (set_error).
 */
tensor_t *loss_wasserstein(const tensor_t *pred, const tensor_t *target)
{
    return wasserstein("loss_wasserstein", pred, target, false);
}

/**
 * @brief Gradient de loss_wasserstein par rapport à pred.
 * @param pred Scores du critique sur les échantillons générés.
 * @param target Scores sur les échantillons réels.
 * @return Un tenseur de la forme de pred rempli de -1/n, ou NULL (set_error).
 */
tensor_t *loss_wasserstein_grad(const tensor_t *pred, const tensor_t *target)
{
    return wasserstein("loss_wasserstein_grad", pred, target, true);
}
