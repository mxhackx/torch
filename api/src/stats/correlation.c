/**
 * @file
 * @brief Covariance, corrélation de Pearson et régression linéaire de deux vecteurs.
 */
#include "main.h"

/**
 * @brief Valide deux vecteurs de même longueur non nulle.
 *
 * @param caller Nom de la fonction publique, pour les messages d'erreur.
 * @param x Premier vecteur.
 * @param y Second vecteur.
 * @return true si valides, false sinon (un message est écrit).
 */
static bool check_pair(const char *caller, const tensor_t *x, const tensor_t *y)
{
    if (!tensor_usable(caller, x) || !tensor_usable(caller, y))
        return false;
    if (x->ndim != 1 || y->ndim != 1){
        set_error("%s: x and y must be 1D got %d and %d dimensions", caller, x->ndim, y->ndim);
        return false;
    }
    if (x->shape[0] != y->shape[0] || x->shape[0] == 0){
        set_error("%s: x and y must have the same non-zero length got %" PRIu64 " and %" PRIu64, caller, x->shape[0], y->shape[0]);
        return false;
    }
    return true;
}

/**
 * @brief Centre un vecteur sur sa moyenne, en float64.
 *
 * @param tensor Vecteur source.
 * @param mean Reçoit la moyenne.
 * @return x − x̄ en float64, ou NULL en cas d'échec.
 */
static tensor_t *centered(const tensor_t *tensor, double *mean)
{
    tensor_t *src = tensor_cast(tensor, DT_FLOAT64);
    tensor_t *m = src ? stats_mean(src, 0, true) : NULL;
    tensor_t *dev = NULL;

    if (m){
        *mean = READ_AS(double, tensor_const_data(m), m->dtype);
        dev = tensor_sub_broadcast(src, m);
    }
    tensor_release(src);
    tensor_release(m);
    return dev;
}

/**
 * @brief Somme des produits terme à terme de deux vecteurs float64.
 *
 * @param a Premier vecteur.
 * @param b Second vecteur.
 * @param out Reçoit la somme.
 * @param keep Si non NULL, reçoit un tenseur de résultat (à libérer) ; sinon libéré.
 * @return true en cas de succès, false sinon.
 */
static bool dot(const tensor_t *a, const tensor_t *b, double *out, tensor_t **keep)
{
    tensor_t *prod = tensor_mul(a, b);
    tensor_t *sum = prod ? tensor_sum(prod, 0, false) : NULL;

    tensor_release(prod);
    if (!sum)
        return false;
    *out = READ_AS(double, tensor_const_data(sum), sum->dtype);
    if (keep)
        *keep = sum;
    else
        tensor_release(sum);
    return true;
}

/**
 * @brief Calcule Σ dx·dy, Σ dx², Σ dy² et les deux moyennes.
 *
 * @param x Premier vecteur.
 * @param y Second vecteur.
 * @param s Reçoit Σ dx·dy, Σ dx², Σ dy².
 * @param m Reçoit x̄ et ȳ.
 * @param keep Si non NULL, reçoit un tenseur float64 d'un élément (à libérer).
 * @return true en cas de succès, false sinon (rien à libérer).
 */
static bool cross(const tensor_t *x, const tensor_t *y, double s[3], double m[2], tensor_t **keep)
{
    tensor_t *dx = centered(x, &m[0]);
    tensor_t *dy = dx ? centered(y, &m[1]) : NULL;
    bool ok = dy && dot(dx, dy, &s[0], keep) && dot(dx, dx, &s[1], NULL) && dot(dy, dy, &s[2], NULL);

    if (!ok && keep && *keep){
        tensor_release(*keep);
        *keep = NULL;
    }
    tensor_release(dx);
    tensor_release(dy);
    return ok;
}

/**
 * @brief Covariance Σ (x_i − x̄)(y_i − ȳ) / (n − ddof).
 *
 * @param x Premier vecteur 1D.
 * @param y Second vecteur 1D, de même longueur.
 * @param ddof Degrés de liberté retirés de n ; n − ddof doit être > 0.
 * @return Un nouveau tenseur float64 d'un élément, ou NULL en cas d'échec.
 */
tensor_t *stats_cov(const tensor_t *x, const tensor_t *y, int64_t ddof)
{
    double s[3];
    double m[2];
    tensor_t *out = NULL;

    if (!check_pair("stats_cov", x, y))
        return NULL;
    if (ddof < 0 || (uint64_t)ddof >= x->shape[0]){
        set_error("stats_cov: invalid ddof got %" PRId64 " must be between [0, %" PRIu64 "[", ddof, x->shape[0]);
        return NULL;
    }
    if (!cross(x, y, s, m, &out))
        return NULL;
    *(double *)tensor_data(out) = s[0] / (double)(x->shape[0] - (uint64_t)ddof);
    return out;
}

/**
 * @brief Corrélation de Pearson Σ dx·dy / √(Σ dx² Σ dy²).
 *
 * @param x Premier vecteur 1D.
 * @param y Second vecteur 1D, de même longueur.
 * @return Un nouveau tenseur float64 d'un élément dans [-1, 1], ou NULL en cas d'échec.
 * @note Un vecteur constant (variance nulle) donne NaN.
 */
tensor_t *stats_pearson(const tensor_t *x, const tensor_t *y)
{
    double s[3];
    double m[2];
    tensor_t *out = NULL;

    if (!check_pair("stats_pearson", x, y) || !cross(x, y, s, m, &out))
        return NULL;
    *(double *)tensor_data(out) = s[0] / sqrt(s[1] * s[2]);
    return out;
}

/**
 * @brief Droite des moindres carrés : slope = cov(x, y) / var(x), intercept = ȳ − slope · x̄.
 *
 * @param x Variable explicative, vecteur 1D.
 * @param y Variable expliquée, vecteur 1D de même longueur.
 * @param slope Reçoit la pente.
 * @param intercept Reçoit l'ordonnée à l'origine.
 * @return true en cas de succès, false sinon (x constant, pointeur NULL, vecteurs invalides).
 */
bool stats_linregress(const tensor_t *x, const tensor_t *y, double *slope, double *intercept)
{
    double s[3];
    double m[2];

    if (!slope || !intercept){
        set_error("stats_linregress: slope or intercept is NULL");
        return false;
    }
    if (!check_pair("stats_linregress", x, y) || !cross(x, y, s, m, NULL))
        return false;
    if (s[1] == 0.0){
        set_error("stats_linregress: x has zero variance");
        return false;
    }
    *slope = s[0] / s[1];
    *intercept = m[1] - *slope * m[0];
    return true;
}
