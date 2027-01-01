/**
 * @file
 * @brief Pertes quadratiques pondérée et racine : weighted_mse et rmse.
 */
#include "main.h"
#include <math.h>

/**
 * @brief Vérifie les poids et les copie en float64 contigu.
 * @param caller Nom de la fonction publique, pour les erreurs.
 * @param pred Prédictions, qui donnent la forme attendue.
 * @param weight Poids.
 * @param w Reçoit la copie (à libérer), NULL en cas d'échec.
 * @return true si les poids ont la forme de pred, false sinon (set_error).
 */
static bool load_weight(const char *caller, const tensor_t *pred, const tensor_t *weight,
                        tensor_t **w)
{
    *w = NULL;
    if (!loss_check_pair(caller, pred, weight))
        return false;
    *w = tensor_cast(weight, DT_FLOAT64);
    return *w != NULL;
}

/**
 * @brief Calcule les n termes w (pred - target)², ou leurs dérivées.
 * @param caller Nom de la fonction publique, pour les erreurs.
 * @param n Nombre d'éléments.
 * @param p Prédictions.
 * @param t Cibles.
 * @param w Poids.
 * @param want_grad true pour 2 w (pred - target), false pour w (pred - target)².
 * @param buf Reçoit les n résultats.
 * @return true si tous les poids sont positifs ou nuls, false sinon (set_error).
 */
static bool weighted_terms(const char *caller, size_t n, const double *p, const double *t,
                           const double *w, bool want_grad, double *buf)
{
    double e;

    for (size_t i = 0; i < n; i++){
        if (!(w[i] >= 0.0)){
            set_error("%s: weight %g must not be negative", caller, w[i]);
            return false;
        }
        e = p[i] - t[i];
        buf[i] = want_grad ? 2.0 * w[i] * e : w[i] * e * e;
    }
    return true;
}

/**
 * @brief Calcule weighted_mse ou son gradient.
 * @param caller Nom de la fonction publique, pour les erreurs.
 * @param pred Prédictions.
 * @param target Cibles.
 * @param weight Poids de chaque élément, de la forme de pred.
 * @param reduction Mode de réduction.
 * @param want_grad true pour le gradient, false pour la valeur.
 * @return Un nouveau tenseur, ou NULL (set_error).
 */
static tensor_t *weighted(const char *caller, const tensor_t *pred, const tensor_t *target,
                          const tensor_t *weight, reduction_t reduction, bool want_grad)
{
    tensor_t *p;
    tensor_t *t;
    tensor_t *w = NULL;
    tensor_t *out = NULL;
    double *buf;
    size_t n;

    if (!loss_check_reduction(caller, reduction) || !loss_load_pair(caller, pred, target, &p, &t))
        return NULL;
    n = tensor_numel(pred);
    buf = malloc(n * sizeof(*buf));
    if (!buf)
        set_error("%s: allocation of %zu values failed", caller, n);
    else if (load_weight(caller, pred, weight, &w)
             && weighted_terms(caller, n, tensor_data(p), tensor_data(t), tensor_data(w),
                               want_grad, buf))
        out = loss_finish(pred, buf, n, reduction, want_grad);
    tensor_release(w);
    free(buf);
    tensor_release(p);
    tensor_release(t);
    return out;
}

/**
 * @brief Erreur quadratique pondérée : w (pred - target)².
 * @param pred Prédictions.
 * @param target Cibles, de la forme de pred.
 * @param weight Poids de chaque élément, de la forme de pred, positifs ou nuls.
 * @param reduction Mode de réduction.
 * @return Un nouveau tenseur, ou NULL (set_error).
 * @note REDUCTION_MEAN divise par le nombre d'éléments, pas par la somme des poids.
 */
tensor_t *loss_weighted_mse(const tensor_t *pred, const tensor_t *target,
                            const tensor_t *weight, reduction_t reduction)
{
    return weighted("loss_weighted_mse", pred, target, weight, reduction, false);
}

/**
 * @brief Gradient de loss_weighted_mse par rapport à pred.
 * @param pred Prédictions.
 * @param target Cibles.
 * @param weight Poids.
 * @param reduction Mode de réduction.
 * @return Un tenseur de la forme de pred : 2 w (pred - target), divisé par le nombre d'éléments pour la moyenne, ou NULL.
 */
tensor_t *loss_weighted_mse_grad(const tensor_t *pred, const tensor_t *target,
                                 const tensor_t *weight, reduction_t reduction)
{
    return weighted("loss_weighted_mse_grad", pred, target, weight, reduction, true);
}

/**
 * @brief Calcule les écarts pred - target et la somme de leurs carrés.
 * @param n Nombre d'éléments.
 * @param p Prédictions.
 * @param t Cibles.
 * @param buf Reçoit les n écarts.
 * @return La somme des carrés.
 */
static double diffs(size_t n, const double *p, const double *t, double *buf)
{
    double sum = 0.0;

    for (size_t i = 0; i < n; i++){
        buf[i] = p[i] - t[i];
        sum += buf[i] * buf[i];
    }
    return sum;
}

/**
 * @brief Calcule rmse ou son gradient.
 * @param caller Nom de la fonction publique, pour les erreurs.
 * @param pred Prédictions.
 * @param target Cibles.
 * @param want_grad true pour le gradient, false pour la valeur.
 * @return Un nouveau tenseur, ou NULL (set_error).
 */
static tensor_t *root_mean_square(const char *caller, const tensor_t *pred,
                                  const tensor_t *target, bool want_grad)
{
    tensor_t *p;
    tensor_t *t;
    tensor_t *out = NULL;
    double *buf;
    double rmse;
    size_t n;

    if (!loss_load_pair(caller, pred, target, &p, &t))
        return NULL;
    n = tensor_numel(pred);
    buf = malloc(n * sizeof(*buf));
    if (!buf){
        set_error("%s: allocation of %zu values failed", caller, n);
    } else {
        rmse = sqrt(diffs(n, tensor_data(p), tensor_data(t), buf) / (double)n);
        for (size_t i = 0; want_grad && i < n; i++)
            buf[i] = rmse > 0.0 ? buf[i] / ((double)n * rmse) : 0.0;
        out = want_grad ? loss_make(tensor_dtype(pred), tensor_ndim(pred), tensor_shape(pred), buf)
                        : loss_make(tensor_dtype(pred), 0, NULL, &rmse);
    }
    free(buf);
    tensor_release(p);
    tensor_release(t);
    return out;
}

/**
 * @brief Racine de l'erreur quadratique moyenne.
 * @param pred Prédictions.
 * @param target Cibles, de la forme de pred.
 * @return Un scalaire, ou NULL (set_error).
 */
tensor_t *loss_rmse(const tensor_t *pred, const tensor_t *target)
{
    return root_mean_square("loss_rmse", pred, target, false);
}

/**
 * @brief Gradient de loss_rmse par rapport à pred.
 * @param pred Prédictions.
 * @param target Cibles.
 * @return Un tenseur de la forme de pred : (pred - target) / (n rmse), ou 0 si rmse vaut 0, ou NULL (set_error).
 */
tensor_t *loss_rmse_grad(const tensor_t *pred, const tensor_t *target)
{
    return root_mean_square("loss_rmse_grad", pred, target, true);
}
