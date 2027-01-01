/**
 * @file
 * @brief Loi uniforme continue et inégalité de Tchebychev.
 */
#include "main.h"

/**
 * @brief Vérifie que l'intervalle [a, b] est valide.
 * @param caller Nom de la fonction publique.
 * @param a Borne basse.
 * @param b Borne haute.
 * @return true si a < b et finis, false sinon (set_error).
 */
static bool check_interval(const char *caller, double a, double b)
{
    if (!(a < b) || !isfinite(a) || !isfinite(b)){
        set_error("%s: need finite a < b, got a=%g and b=%g", caller, a, b);
        return false;
    }
    return true;
}

/**
 * @brief Densité de la loi uniforme sur [a, b].
 * @param x Le point.
 * @param a Borne basse.
 * @param b Borne haute, strictement supérieure à a.
 * @return 1 / (b - a) dans [a, b], 0 ailleurs ; NaN (set_error) si invalide.
 */
double proba_uniform_pdf(double x, double a, double b)
{
    if (!check_interval("proba_uniform_pdf", a, b))
        return NAN;
    return x >= a && x <= b ? 1.0 / (b - a) : 0.0;
}

/**
 * @brief Fonction de répartition de la loi uniforme sur [a, b].
 * @param x Le point.
 * @param a Borne basse.
 * @param b Borne haute, strictement supérieure à a.
 * @return (x - a) / (b - a) borné à [0, 1] ; NaN (set_error) si invalide.
 */
double proba_uniform_cdf(double x, double a, double b)
{
    if (!check_interval("proba_uniform_cdf", a, b))
        return NAN;
    if (x <= a)
        return 0.0;
    return x >= b ? 1.0 : (x - a) / (b - a);
}

/**
 * @brief Borne de Tchebychev : P(|X - E[X]| >= epsilon) <= sigma² / epsilon².
 * @param std Écart type, positif ou nul.
 * @param epsilon Écart, strictement positif.
 * @return min(1, std² / epsilon²) ; NaN (set_error) si invalide.
 */
double proba_chebyshev_bound(double std, double epsilon)
{
    double bound;

    if (!(std >= 0.0) || !(epsilon > 0.0)){
        set_error("proba_chebyshev_bound: need std >= 0 and epsilon > 0, got std=%g and epsilon=%g",
                  std, epsilon);
        return NAN;
    }
    bound = std * std / (epsilon * epsilon);
    return bound > 1.0 ? 1.0 : bound;
}
