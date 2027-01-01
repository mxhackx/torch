/**
 * @file
 * @brief Quantile de la loi normale.
 */
#include "main.h"

/**
 * @brief Queue de la loi normale centrée réduite : P(Z > z).
 * @param z Le point, positif ou nul.
 * @param unused Paramètre ignoré (signature de proba_invert).
 * @return 0.5 erfc(z / sqrt 2).
 */
static double upper_tail(double z, double unused)
{
    (void)unused;
    return 0.5 * erfc(z / sqrt(2.0));
}

/**
 * @brief Quantile de la loi normale N(mu, sigma²).
 * @param p Probabilité, dans [0, 1].
 * @param mu Moyenne.
 * @param sigma Écart type, strictement positif.
 * @return Le x tel que P(X <= x) = p (-inf si p = 0, +inf si p = 1) ; NaN (set_error) si invalide.
 * @note Calculé en inversant la queue 0.5 erfc(z / sqrt 2) sur le côté le plus précis, par symétrie.
 */
double proba_normal_ppf(double p, double mu, double sigma)
{
    double z;

    if (!(p >= 0.0 && p <= 1.0) || !(sigma > 0.0) || !isfinite(sigma)){
        set_error("proba_normal_ppf: need p in [0, 1] and a positive finite sigma, got p=%g and sigma=%g",
                  p, sigma);
        return NAN;
    }
    if (p == 0.0 || p == 1.0)
        return p == 0.0 ? -INFINITY : INFINITY;
    if (p == 0.5)
        return mu;
    z = p < 0.5 ? -proba_invert(upper_tail, 0.0, p, true)
                : proba_invert(upper_tail, 0.0, 1.0 - p, true);
    return mu + sigma * z;
}
