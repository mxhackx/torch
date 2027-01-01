/**
 * @file
 * @brief Loi du khi-deux : densité, répartition et quantile.
 */
#include "main.h"

/**
 * @brief Vérifie le nombre de degrés de liberté.
 * @param caller Nom de la fonction publique.
 * @param df Degrés de liberté.
 * @return true si strictement positifs et finis, false sinon (set_error).
 */
static bool check_df(const char *caller, double df)
{
    if (!(df > 0.0) || !isfinite(df)){
        set_error("%s: df must be positive and finite, got %g", caller, df);
        return false;
    }
    return true;
}

/**
 * @brief Densité de la loi du khi-deux.
 * @param x Le point.
 * @param df Degrés de liberté, strictement positifs.
 * @return La densité en x (0 si x < 0) ; NaN (set_error) si df est invalide.
 */
double proba_chi2_pdf(double x, double df)
{
    double k;

    if (!check_df("proba_chi2_pdf", df))
        return NAN;
    if (x < 0.0)
        return 0.0;
    k = df / 2.0;
    if (x == 0.0)
        return df < 2.0 ? INFINITY : (df == 2.0 ? 0.5 : 0.0);
    return exp((k - 1.0) * log(x) - x / 2.0 - k * log(2.0) - lgamma(k));
}

/**
 * @brief Fonction de répartition de la loi du khi-deux.
 * @param x Le point.
 * @param df Degrés de liberté, strictement positifs.
 * @return P(X <= x) = P(df / 2, x / 2) ; NaN (set_error) si df est invalide.
 */
double proba_chi2_cdf(double x, double df)
{
    if (!check_df("proba_chi2_cdf", df))
        return NAN;
    if (x <= 0.0)
        return 0.0;
    return isinf(x) ? 1.0 : proba_gamma_inc(df / 2.0, x / 2.0);
}

/**
 * @brief Répartition à deux arguments, pour proba_invert.
 * @param x Le point.
 * @param df Degrés de liberté.
 * @return P(X <= x).
 */
static double cdf_fn(double x, double df)
{
    return proba_chi2_cdf(x, df);
}

/**
 * @brief Quantile de la loi du khi-deux.
 * @param p Probabilité, dans [0, 1].
 * @param df Degrés de liberté, strictement positifs.
 * @return Le x tel que P(X <= x) = p (0 si p = 0, +inf si p = 1) ; NaN (set_error) si invalide.
 */
double proba_chi2_ppf(double p, double df)
{
    if (!(p >= 0.0 && p <= 1.0)){
        set_error("proba_chi2_ppf: p must be in [0, 1], got %g", p);
        return NAN;
    }
    if (!check_df("proba_chi2_ppf", df))
        return NAN;
    if (p == 0.0 || p == 1.0)
        return p == 0.0 ? 0.0 : INFINITY;
    return proba_invert(cdf_fn, df, p, false);
}
