/**
 * @file
 * @brief Lois discrètes : Bernoulli, binomiale, Poisson.
 */
#include "main.h"

/**
 * @brief Vérifie qu'une probabilité est dans [0, 1].
 * @param caller Nom de la fonction publique.
 * @param p La probabilité.
 * @return true si valide, false sinon (set_error).
 */
static bool check_p(const char *caller, double p)
{
    if (!(p >= 0.0 && p <= 1.0)){
        set_error("%s: p must be in [0, 1], got %g", caller, p);
        return false;
    }
    return true;
}

/**
 * @brief Loi de Bernoulli : P(X = x).
 * @param p Probabilité de succès, dans [0, 1].
 * @param x Résultat (0 ou 1).
 * @return p si x = 1, 1 - p si x = 0, 0 sinon ; NaN (set_error) si p est invalide.
 */
double proba_bernoulli_pmf(double p, int64_t x)
{
    if (!check_p("proba_bernoulli_pmf", p))
        return NAN;
    if (x == 1)
        return p;
    return x == 0 ? 1.0 - p : 0.0;
}

/**
 * @brief Loi binomiale B(n, p) : P(X = k).
 * @param p Probabilité de succès, dans [0, 1].
 * @param n Nombre d'épreuves, positif ou nul.
 * @param k Nombre de succès.
 * @return C(n, k) p^k (1-p)^(n-k), 0 si k est hors de [0, n] ; NaN (set_error) si invalide.
 */
double proba_binomial_pmf(double p, int64_t n, int64_t k)
{
    if (!check_p("proba_binomial_pmf", p))
        return NAN;
    if (n < 0){
        set_error("proba_binomial_pmf: n must not be negative, got %" PRId64, n);
        return NAN;
    }
    if (k < 0 || k > n)
        return 0.0;
    if (p == 0.0 || p == 1.0)
        return (p == 0.0) == (k == 0) ? 1.0 : 0.0;
    return exp(lgamma((double)n + 1.0) - lgamma((double)k + 1.0) - lgamma((double)(n - k) + 1.0)
               + (double)k * log(p) + (double)(n - k) * log1p(-p));
}

/**
 * @brief Loi de Poisson : P(X = k).
 * @param lambda Intensité, positive ou nulle.
 * @param k Nombre d'événements.
 * @return exp(-lambda) lambda^k / k!, 0 si k < 0 ; NaN (set_error) si lambda est invalide.
 */
double proba_poisson_pmf(double lambda, int64_t k)
{
    if (!(lambda >= 0.0) || !isfinite(lambda)){
        set_error("proba_poisson_pmf: lambda must be finite and not negative, got %g", lambda);
        return NAN;
    }
    if (k < 0)
        return 0.0;
    if (lambda == 0.0)
        return k == 0 ? 1.0 : 0.0;
    return exp((double)k * log(lambda) - lambda - lgamma((double)k + 1.0));
}

/**
 * @brief Fonction de répartition binomiale : P(X <= k).
 * @param p Probabilité de succès, dans [0, 1].
 * @param n Nombre d'épreuves, positif ou nul.
 * @param k Borne.
 * @return P(X <= k) ; NaN (set_error) si invalide.
 */
double proba_binomial_cdf(double p, int64_t n, int64_t k)
{
    if (!check_p("proba_binomial_cdf", p))
        return NAN;
    if (n < 0){
        set_error("proba_binomial_cdf: n must not be negative, got %" PRId64, n);
        return NAN;
    }
    if (k < 0)
        return 0.0;
    if (k >= n)
        return 1.0;
    if (p == 0.0 || p == 1.0)
        return p == 0.0 ? 1.0 : 0.0;
    return proba_beta_inc((double)(n - k), (double)k + 1.0, 1.0 - p);
}

/**
 * @brief Fonction de répartition de Poisson : P(X <= k).
 * @param lambda Intensité, positive ou nulle.
 * @param k Borne.
 * @return P(X <= k) ; NaN (set_error) si lambda est invalide.
 */
double proba_poisson_cdf(double lambda, int64_t k)
{
    if (!(lambda >= 0.0) || !isfinite(lambda)){
        set_error("proba_poisson_cdf: lambda must be finite and not negative, got %g", lambda);
        return NAN;
    }
    if (k < 0)
        return 0.0;
    if (lambda == 0.0)
        return 1.0;
    return 1.0 - proba_gamma_inc((double)k + 1.0, lambda);
}
