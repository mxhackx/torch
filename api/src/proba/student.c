/**
 * @file
 * @brief Loi de Student : densité, répartition et quantile.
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
 * @brief Queue de la loi de Student : P(T > t) pour t >= 0.
 * @param t Le point, positif ou nul.
 * @param df Degrés de liberté.
 * @return 0.5 I_{df / (df + t²)}(df / 2, 1 / 2).
 */
static double upper_tail(double t, double df)
{
    return 0.5 * proba_beta_inc(df / 2.0, 0.5, df / (df + t * t));
}

/**
 * @brief Densité de la loi de Student.
 * @param t Le point.
 * @param df Degrés de liberté, strictement positifs.
 * @return La densité en t ; NaN (set_error) si df est invalide.
 */
double proba_student_pdf(double t, double df)
{
    if (!check_df("proba_student_pdf", df))
        return NAN;
    return exp(lgamma((df + 1.0) / 2.0) - lgamma(df / 2.0) - 0.5 * log(df * 3.14159265358979323846)
               - (df + 1.0) / 2.0 * log1p(t * t / df));
}

/**
 * @brief Fonction de répartition de la loi de Student.
 * @param t Le point.
 * @param df Degrés de liberté, strictement positifs.
 * @return P(T <= t) ; NaN (set_error) si df est invalide.
 */
double proba_student_cdf(double t, double df)
{
    if (!check_df("proba_student_cdf", df))
        return NAN;
    if (isinf(t))
        return t < 0.0 ? 0.0 : 1.0;
    return t < 0.0 ? upper_tail(-t, df) : 1.0 - upper_tail(t, df);
}

/**
 * @brief Quantile de la loi de Student.
 * @param p Probabilité, dans [0, 1].
 * @param df Degrés de liberté, strictement positifs.
 * @return Le t tel que P(T <= t) = p (infini si p vaut 0 ou 1) ; NaN (set_error) si invalide.
 */
double proba_student_ppf(double p, double df)
{
    if (!(p >= 0.0 && p <= 1.0) || !check_df("proba_student_ppf", df)){
        if (p < 0.0 || p > 1.0 || isnan(p))
            set_error("proba_student_ppf: p must be in [0, 1], got %g", p);
        return NAN;
    }
    if (p == 0.0 || p == 1.0)
        return p == 0.0 ? -INFINITY : INFINITY;
    if (p == 0.5)
        return 0.0;
    return p < 0.5 ? -proba_invert(upper_tail, df, p, true)
                   : proba_invert(upper_tail, df, 1.0 - p, true);
}
