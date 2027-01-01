/**
 * @file
 * @brief Loi de Cauchy : densité et répartition.
 */
#include "main.h"

/**
 * @brief Vérifie le paramètre d'échelle.
 * @param caller Nom de la fonction publique.
 * @param gamma Échelle.
 * @return true si strictement positive et finie, false sinon (set_error).
 */
static bool check_scale(const char *caller, double gamma)
{
    if (!(gamma > 0.0) || !isfinite(gamma)){
        set_error("%s: gamma must be positive and finite, got %g", caller, gamma);
        return false;
    }
    return true;
}

/**
 * @brief Densité de la loi de Cauchy.
 * @param x Le point.
 * @param x0 Position.
 * @param gamma Échelle, strictement positive.
 * @return 1 / (pi gamma (1 + ((x - x0) / gamma)²)) ; NaN (set_error) si invalide.
 */
double proba_cauchy_pdf(double x, double x0, double gamma)
{
    double z;

    if (!check_scale("proba_cauchy_pdf", gamma))
        return NAN;
    z = (x - x0) / gamma;
    return 1.0 / (3.14159265358979323846 * gamma * (1.0 + z * z));
}

/**
 * @brief Fonction de répartition de la loi de Cauchy.
 * @param x Le point.
 * @param x0 Position.
 * @param gamma Échelle, strictement positive.
 * @return 1/2 + arctan((x - x0) / gamma) / pi ; NaN (set_error) si invalide.
 */
double proba_cauchy_cdf(double x, double x0, double gamma)
{
    if (!check_scale("proba_cauchy_cdf", gamma))
        return NAN;
    return 0.5 + atan((x - x0) / gamma) / 3.14159265358979323846;
}
