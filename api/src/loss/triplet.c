/**
 * @file
 * @brief Perte triplet sur trois vecteurs : ancre, positif et négatif.
 */
#include "main.h"
#include <math.h>

/**
 * @brief Vérifie un triplet de tenseurs et le copie en float64 contigu.
 * @param caller Nom de la fonction publique, pour les erreurs.
 * @param anchor Ancre.
 * @param positive Exemple positif, de la forme de anchor.
 * @param negative Exemple négatif, de la forme de anchor.
 * @param a Reçoit les trois copies (à libérer), NULL en cas d'échec.
 * @return true si les trois tenseurs ont la même forme, false sinon (set_error).
 */
static bool load_triplet(const char *caller, const tensor_t *anchor, const tensor_t *positive,
                         const tensor_t *negative, tensor_t *a[3])
{
    a[0] = a[1] = a[2] = NULL;
    if (!loss_check_pair(caller, anchor, positive) || !loss_check_pair(caller, anchor, negative))
        return false;
    a[0] = tensor_cast(anchor, DT_FLOAT64);
    a[1] = tensor_cast(positive, DT_FLOAT64);
    a[2] = tensor_cast(negative, DT_FLOAT64);
    if (a[0] && a[1] && a[2])
        return true;
    for (int i = 0; i < 3; i++){
        tensor_release(a[i]);
        a[i] = NULL;
    }
    return false;
}

/**
 * @brief Distance euclidienne entre deux vecteurs.
 * @param n Nombre d'éléments.
 * @param a Premier vecteur.
 * @param b Second vecteur.
 * @return La distance.
 */
static double distance(size_t n, const double *a, const double *b)
{
    double sum = 0.0;

    for (size_t i = 0; i < n; i++)
        sum += (a[i] - b[i]) * (a[i] - b[i]);
    return sqrt(sum);
}

/**
 * @brief Remplit le gradient (3, n) : ancre, positif, négatif.
 * @param n Nombre d'éléments.
 * @param v Les trois vecteurs.
 * @param dp Distance ancre-positif.
 * @param dn Distance ancre-négatif.
 * @param active true si la perte est strictement positive.
 * @param grad Reçoit 3 * n valeurs.
 */
static void triplet_gradient(size_t n, const double *const v[3], double dp, double dn,
                             bool active, double *grad)
{
    double up;
    double un;

    for (size_t i = 0; i < n; i++){
        up = dp > 0.0 ? (v[0][i] - v[1][i]) / dp : 0.0;
        un = dn > 0.0 ? (v[0][i] - v[2][i]) / dn : 0.0;
        grad[i] = active ? up - un : 0.0;
        grad[n + i] = active ? -up : 0.0;
        grad[2 * n + i] = active ? un : 0.0;
    }
}

/**
 * @brief Calcule la perte triplet ou son gradient.
 * @param caller Nom de la fonction publique, pour les erreurs.
 * @param anchor Ancre.
 * @param positive Exemple positif.
 * @param negative Exemple négatif.
 * @param margin Marge, finie et strictement positive.
 * @param want_grad true pour le gradient, false pour la valeur.
 * @return Un nouveau tenseur, ou NULL (set_error).
 */
static tensor_t *triplet(const char *caller, const tensor_t *anchor, const tensor_t *positive,
                         const tensor_t *negative, double margin, bool want_grad)
{
    tensor_t *a[3];
    tensor_t *out = NULL;
    const double *v[3];
    double *grad;
    double dp;
    double dn;
    double value;
    size_t n;

    if (!(margin > 0.0) || !isfinite(margin)){
        set_error("%s: margin must be positive and finite, got %g", caller, margin);
        return NULL;
    }
    if (!load_triplet(caller, anchor, positive, negative, a))
        return NULL;
    n = tensor_numel(anchor);
    for (int i = 0; i < 3; i++)
        v[i] = tensor_data(a[i]);
    grad = malloc(3 * n * sizeof(*grad));
    if (!grad){
        set_error("%s: allocation of %zu values failed", caller, 3 * n);
    } else {
        dp = distance(n, v[0], v[1]);
        dn = distance(n, v[0], v[2]);
        triplet_gradient(n, v, dp, dn, dp - dn + margin > 0.0, grad);
        value = dp - dn + margin > 0.0 ? dp - dn + margin : 0.0;
        out = want_grad ? loss_make(tensor_dtype(anchor), 2,
                                    (uint64_t[2]){3, n}, grad)
                        : loss_make(tensor_dtype(anchor), 0, NULL, &value);
    }
    free(grad);
    for (int i = 0; i < 3; i++)
        tensor_release(a[i]);
    return out;
}

/**
 * @brief Perte triplet : max(0, d(ancre, positif) - d(ancre, négatif) + margin).
 * @param anchor Ancre, tout le tenseur est un seul vecteur.
 * @param positive Exemple positif, de la forme de anchor.
 * @param negative Exemple négatif, de la forme de anchor.
 * @param margin Marge, finie et strictement positive.
 * @return Un scalaire, ou NULL (set_error).
 */
tensor_t *loss_triplet(const tensor_t *anchor, const tensor_t *positive,
                       const tensor_t *negative, double margin)
{
    return triplet("loss_triplet", anchor, positive, negative, margin, false);
}

/**
 * @brief Gradient de loss_triplet par rapport aux trois vecteurs.
 * @param anchor Ancre.
 * @param positive Exemple positif.
 * @param negative Exemple négatif.
 * @param margin Marge, finie et strictement positive.
 * @return Un tenseur (3, n) : les lignes sont les gradients de l'ancre, du positif et du négatif, nuls si la perte est nulle ; NULL (set_error) en cas d'échec.
 */
tensor_t *loss_triplet_grad(const tensor_t *anchor, const tensor_t *positive,
                            const tensor_t *negative, double margin)
{
    return triplet("loss_triplet_grad", anchor, positive, negative, margin, true);
}
