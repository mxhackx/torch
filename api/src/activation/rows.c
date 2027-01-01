/**
 * @file
 * @brief Moteur des activations appliquées à la dernière dimension.
 */
#include "main.h"
#include <math.h>
#include <string.h>

/**
 * @brief Vérifie x (au moins un axe, fini) et le gradient amont éventuel.
 * @param caller Nom de la fonction publique, pour les erreurs.
 * @param x Entrée.
 * @param upstream Gradient amont, NULL pour la valeur.
 * @return true si tout convient, false sinon (set_error).
 */
static bool check_rows(const char *caller, const tensor_t *x, const tensor_t *upstream)
{
    if (!activation_check_input(caller, x))
        return false;
    if (tensor_ndim(x) < 1){
        set_error("%s: x must have at least one dimension", caller);
        return false;
    }
    if (!upstream)
        return true;
    if (!tensor_usable(caller, upstream))
        return false;
    if (tensor_ndim(upstream) != tensor_ndim(x)
        || memcmp(tensor_shape(upstream), tensor_shape(x), tensor_ndim(x) * sizeof(uint64_t)) != 0){
        set_error("%s: upstream must have the shape of x", caller);
        return false;
    }
    return true;
}

/**
 * @brief Vérifie que toutes les valeurs sont finies.
 * @param caller Nom de la fonction publique, pour les erreurs.
 * @param v Les valeurs.
 * @param n Leur nombre.
 * @return true si toutes sont finies, false sinon (set_error).
 */
static bool check_finite(const char *caller, const double *v, size_t n)
{
    for (size_t i = 0; i < n; i++)
        if (!isfinite(v[i])){
            set_error("%s: x must be finite, got %g", caller, v[i]);
            return false;
        }
    return true;
}

/**
 * @brief Applique la fonction à chaque ligne et construit le résultat.
 * @param x Entrée d'origine : donne la forme et le dtype.
 * @param src Copie float64 de x.
 * @param up Copie float64 du gradient amont, ou NULL.
 * @param fn Fonction par ligne.
 * @return Un nouveau tenseur de la forme de x, ou NULL (set_error).
 */
static tensor_t *run_rows(const tensor_t *x, const tensor_t *src, const tensor_t *up,
                          activation_row_fn fn)
{
    size_t n = tensor_numel(x);
    size_t classes = tensor_shape(x)[tensor_ndim(x) - 1];
    const double *in = tensor_data((tensor_t *)src);
    const double *upd = up ? tensor_data((tensor_t *)up) : NULL;
    tensor_t *out = NULL;
    double *buf = malloc(n * sizeof(*buf));

    if (!buf){
        set_error("activation_rowwise: allocation of %zu values failed", n);
        return NULL;
    }
    for (size_t r = 0; r < n / classes; r++)
        fn(in + r * classes, classes, upd ? upd + r * classes : NULL, buf + r * classes);
    out = activation_make(tensor_dtype(x), tensor_ndim(x), tensor_shape(x), buf);
    free(buf);
    return out;
}

/**
 * @brief Applique une activation à chaque ligne (dernière dimension).
 * @param caller Nom de la fonction publique, pour les erreurs.
 * @param x Entrée : la dernière dimension est celle des classes.
 * @param upstream Gradient amont de la forme de x, NULL pour la valeur.
 * @param fn Fonction par ligne.
 * @return Un nouveau tenseur de la forme de x, ou NULL (set_error).
 */
tensor_t *activation_rowwise(const char *caller, const tensor_t *x, const tensor_t *upstream,
                             activation_row_fn fn)
{
    tensor_t *src = NULL;
    tensor_t *up = NULL;
    tensor_t *out = NULL;

    if (!check_rows(caller, x, upstream))
        return NULL;
    src = tensor_cast(x, DT_FLOAT64);
    up = upstream && src ? tensor_cast(upstream, DT_FLOAT64) : NULL;
    if (src && (!upstream || up) && check_finite(caller, tensor_data(src), tensor_numel(x)))
        out = run_rows(x, src, up, fn);
    tensor_release(src);
    tensor_release(up);
    return out;
}
