/**
 * @file
 * @brief Loi hypergéométrique : masse et répartition.
 */
#include "main.h"

/**
 * @brief Vérifie les paramètres de la loi hypergéométrique.
 * @param caller Nom de la fonction publique.
 * @param total Taille de la population.
 * @param marked Nombre d'éléments marqués.
 * @param draws Taille du tirage.
 * @return true si 0 <= marked <= total et 0 <= draws <= total, false sinon (set_error).
 */
static bool check_hyper(const char *caller, int64_t total, int64_t marked, int64_t draws)
{
    if (total < 0 || marked < 0 || marked > total || draws < 0 || draws > total){
        set_error("%s: need 0 <= marked <= total and 0 <= draws <= total, got total=%" PRId64
                  ", marked=%" PRId64 ", draws=%" PRId64, caller, total, marked, draws);
        return false;
    }
    return true;
}

/**
 * @brief Logarithme du coefficient binomial C(n, k).
 * @param n Taille de l'ensemble.
 * @param k Taille du tirage, dans [0, n].
 * @return ln C(n, k).
 */
static double log_choose(int64_t n, int64_t k)
{
    return lgamma((double)n + 1.0) - lgamma((double)k + 1.0) - lgamma((double)(n - k) + 1.0);
}

/**
 * @brief Loi hypergéométrique : P(X = k), k marqués dans un tirage sans remise.
 * @param total Taille de la population.
 * @param marked Nombre d'éléments marqués.
 * @param draws Taille du tirage.
 * @param k Nombre de marqués tirés.
 * @return C(marked, k) C(total-marked, draws-k) / C(total, draws), 0 si k est impossible ; NaN (set_error).
 */
double proba_hypergeometric_pmf(int64_t total, int64_t marked, int64_t draws, int64_t k)
{
    if (!check_hyper("proba_hypergeometric_pmf", total, marked, draws))
        return NAN;
    if (k < 0 || k > marked || draws - k < 0 || draws - k > total - marked)
        return 0.0;
    return exp(log_choose(marked, k) + log_choose(total - marked, draws - k)
               - log_choose(total, draws));
}

/**
 * @brief Répartition hypergéométrique : P(X <= k).
 * @param total Taille de la population.
 * @param marked Nombre d'éléments marqués.
 * @param draws Taille du tirage.
 * @param k Borne.
 * @return P(X <= k) ; NaN (set_error).
 */
double proba_hypergeometric_cdf(int64_t total, int64_t marked, int64_t draws, int64_t k)
{
    double sum = 0.0;
    int64_t low = draws - (total - marked) > 0 ? draws - (total - marked) : 0;

    if (!check_hyper("proba_hypergeometric_cdf", total, marked, draws))
        return NAN;
    for (int64_t i = low; i <= k && i <= marked && i <= draws; i++)
        sum += proba_hypergeometric_pmf(total, marked, draws, i);
    return sum > 1.0 ? 1.0 : sum;
}
