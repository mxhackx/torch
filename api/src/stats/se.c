/**
 * @file
 * @brief Erreurs standard d'une moyenne et d'une fréquence, avec correction de population finie.
 */
#include "main.h"

/**
 * @brief Calcule le facteur √((N − n) / (N − 1)) d'un tirage sans remise.
 *
 * @param caller Nom de la fonction publique, pour le message d'erreur.
 * @param n Taille de l'échantillon, au moins 1.
 * @param population Taille N de la population, 0 pour une population infinie.
 * @param factor Reçoit le facteur (1 si population vaut 0).
 * @return true si les arguments sont valides, false sinon (un message est écrit).
 */
static bool finite_factor(const char *caller, uint64_t n, uint64_t population, double *factor)
{
    if (n == 0){
        set_error("%s: n must be strictly positive", caller);
        return false;
    }
    if (population != 0 && population < n){
        set_error("%s: population got %" PRIu64 " must be 0 or >= n got %" PRIu64, caller, population, n);
        return false;
    }
    if (population == 0)
        *factor = 1.0;
    else if (population == 1)
        *factor = 0.0;
    else
        *factor = sqrt(((double)population - (double)n) / ((double)population - 1.0));
    return true;
}

/**
 * @brief Erreur standard de la moyenne, std / √n, corrigée si la population est finie.
 *
 * @param std Écart-type de l'échantillon, positif ou nul.
 * @param n Taille de l'échantillon, au moins 1.
 * @param population Taille N de la population, 0 pour une population infinie.
 * @return L'erreur standard, ou NAN en cas d'erreur.
 * @note Avec N > 0, le résultat est multiplié par √((N − n) / (N − 1)).
 */
double stats_se_mean(double std, uint64_t n, uint64_t population)
{
    double factor;

    if (isnan(std) || std < 0){
        set_error("stats_se_mean: invalid std got %f must be >= 0", std);
        return NAN;
    }
    if (!finite_factor("stats_se_mean", n, population, &factor))
        return NAN;
    return std / sqrt((double)n) * factor;
}

/**
 * @brief Erreur standard d'une fréquence, √(p(1 − p) / n), même correction que stats_se_mean.
 *
 * @param p Fréquence observée, entre 0 et 1.
 * @param n Taille de l'échantillon, au moins 1.
 * @param population Taille N de la population, 0 pour une population infinie.
 * @return L'erreur standard, ou NAN en cas d'erreur.
 */
double stats_se_freq(double p, uint64_t n, uint64_t population)
{
    double factor;

    if (isnan(p) || p < 0 || p > 1){
        set_error("stats_se_freq: invalid p got %f must be between [0, 1]", p);
        return NAN;
    }
    if (!finite_factor("stats_se_freq", n, population, &factor))
        return NAN;
    return sqrt(p * (1 - p) / (double)n) * factor;
}
