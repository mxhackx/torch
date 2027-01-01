/**
 * @file
 * @brief Loi normale : densité et répartition.
 */
#include "main.h"

/**
 * @brief Densité de la loi normale N(mu, sigma²).
 * @param x Le point.
 * @param mu Moyenne.
 * @param sigma Écart type, strictement positif.
 * @return La densité en x ; NaN (set_error) si sigma est invalide.
 */
double proba_normal_pdf(double x, double mu, double sigma)
{
    double z;

    if (!(sigma > 0.0) || !isfinite(sigma)){
        set_error("proba_normal_pdf: sigma must be positive and finite, got %g", sigma);
        return NAN;
    }
    z = (x - mu) / sigma;
    return 0.3989422804014327 / sigma * exp(-0.5 * z * z);
}

/**
 * @brief Fonction de répartition de la loi normale N(mu, sigma²).
 * @param x Le point.
 * @param mu Moyenne.
 * @param sigma Écart type, strictement positif.
 * @return P(X <= x) ; NaN (set_error) si sigma est invalide.
 */
double proba_normal_cdf(double x, double mu, double sigma)
{
    if (!(sigma > 0.0) || !isfinite(sigma)){
        set_error("proba_normal_cdf: sigma must be positive and finite, got %g", sigma);
        return NAN;
    }
    return 0.5 * erfc(-(x - mu) / (sigma * sqrt(2.0)));
}
