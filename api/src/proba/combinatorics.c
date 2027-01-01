/**
 * @file
 * @brief Combinatoire : factorielle, arrangements, combinaisons, permutations circulaires.
 */
#include "main.h"

/**
 * @brief Vérifie les paramètres (n, k) d'une fonction de dénombrement.
 * @param caller Nom de la fonction publique.
 * @param n Taille de l'ensemble.
 * @param k Taille du tirage.
 * @param bounded true si k doit être inférieur ou égal à n.
 * @return true si valides, false sinon (set_error).
 */
static bool check_count(const char *caller, int64_t n, int64_t k, bool bounded)
{
    if (n < 0 || k < 0){
        set_error("%s: n and k must not be negative, got n=%" PRId64 " and k=%" PRId64, caller, n, k);
        return false;
    }
    if (bounded && k > n){
        set_error("%s: k must not exceed n, got n=%" PRId64 " and k=%" PRId64, caller, n, k);
        return false;
    }
    return true;
}

/**
 * @brief Factorielle n!.
 * @param n Entier positif ou nul.
 * @return n! (inf au-delà de 170), ou NaN (set_error) si n est négatif.
 */
double proba_factorial(int64_t n)
{
    double result = 1.0;

    if (n < 0){
        set_error("proba_factorial: n must not be negative, got %" PRId64, n);
        return NAN;
    }
    for (int64_t i = 2; i <= n && isfinite(result); i++)
        result *= (double)i;
    return result;
}

/**
 * @brief Arrangements sans répétition A(n, k) = n! / (n - k)!.
 * @param n Taille de l'ensemble.
 * @param k Taille du tirage, au plus n.
 * @return A(n, k), ou NaN (set_error).
 */
double proba_arrangement(int64_t n, int64_t k)
{
    double result = 1.0;

    if (!check_count("proba_arrangement", n, k, true))
        return NAN;
    for (int64_t i = 0; i < k; i++)
        result *= (double)(n - i);
    return result;
}

/**
 * @brief Combinaisons sans répétition C(n, k) = n! / (k! (n - k)!).
 * @param n Taille de l'ensemble.
 * @param k Taille du tirage, au plus n.
 * @return C(n, k), ou NaN (set_error).
 */
double proba_combination(int64_t n, int64_t k)
{
    double result = 1.0;

    if (!check_count("proba_combination", n, k, true))
        return NAN;
    if (k > n - k)
        k = n - k;
    for (int64_t i = 1; i <= k; i++)
        result = result * (double)(n - k + i) / (double)i;
    return round(result);
}

/**
 * @brief Arrangements avec répétition : n^k.
 * @param n Taille de l'ensemble.
 * @param k Taille du tirage.
 * @return n^k, ou NaN (set_error).
 */
double proba_arrangement_repeat(int64_t n, int64_t k)
{
    if (!check_count("proba_arrangement_repeat", n, k, false))
        return NAN;
    return pow((double)n, (double)k);
}

/**
 * @brief Permutations circulaires de n objets : (n - 1)!.
 * @param n Nombre d'objets, au moins 1.
 * @return (n - 1)!, ou NaN (set_error).
 */
double proba_permutation_circular(int64_t n)
{
    if (n < 1){
        set_error("proba_permutation_circular: n must be at least 1, got %" PRId64, n);
        return NAN;
    }
    return proba_factorial(n - 1);
}
