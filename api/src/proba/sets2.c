/**
 * @file
 * @brief Événements : Bayes, indépendance, différence symétrique, disjonction, réunion de plusieurs.
 */
#include "main.h"

/** @brief Écart toléré entre deux probabilités calculées par comptage. */
#define PROBA_TOLERANCE 1e-12

/**
 * @brief Formule de Bayes : P(A | B) = P(B | A) P(A) / P(B).
 * @param space Les résultats possibles, équiprobables.
 * @param a Résultats de l'événement A, de probabilité non nulle.
 * @param b Résultats de l'événement B, de probabilité non nulle.
 * @return P(A | B), ou NaN (set_error).
 */
double proba_bayes(const tensor_t *space, const tensor_t *a, const tensor_t *b)
{
    double pa = proba_count("proba_bayes", space, &a, 1, true);
    double pb = proba_count("proba_bayes", space, &b, 1, true);
    double b_given_a;

    if (isnan(pa) || isnan(pb))
        return NAN;
    if (pa == 0.0 || pb == 0.0){
        set_error("proba_bayes: P(%s) is 0, Bayes' formula is undefined", pa == 0.0 ? "A" : "B");
        return NAN;
    }
    b_given_a = proba_intersection(space, a, b) / pa;
    return b_given_a * pa / pb;
}

/**
 * @brief Dit si deux événements sont indépendants : P(A et B) = P(A) P(B).
 * @param space Les résultats possibles, équiprobables.
 * @param a Résultats de l'événement A.
 * @param b Résultats de l'événement B.
 * @param result Reçoit la réponse.
 * @return true si le calcul a réussi, false sinon (set_error).
 */
bool proba_is_independent(const tensor_t *space, const tensor_t *a, const tensor_t *b,
                          bool *result)
{
    double pa = proba_count("proba_is_independent", space, &a, 1, true);
    double pb = proba_count("proba_is_independent", space, &b, 1, true);
    double both = proba_intersection(space, a, b);

    if (!result){
        set_error("proba_is_independent: result is NULL");
        return false;
    }
    if (isnan(pa) || isnan(pb) || isnan(both))
        return false;
    *result = fabs(both - pa * pb) <= PROBA_TOLERANCE;
    return true;
}

/**
 * @brief Probabilité de la différence symétrique : P(A) + P(B) - 2 P(A et B).
 * @param space Les résultats possibles, équiprobables.
 * @param a Résultats de l'événement A.
 * @param b Résultats de l'événement B.
 * @return P(A xor B), ou NaN (set_error).
 */
double proba_symmetric_difference(const tensor_t *space, const tensor_t *a, const tensor_t *b)
{
    double pa = proba_count("proba_symmetric_difference", space, &a, 1, true);
    double pb = proba_count("proba_symmetric_difference", space, &b, 1, true);
    double both = proba_intersection(space, a, b);

    return pa + pb - 2.0 * both;
}

/**
 * @brief Dit si deux événements sont disjoints : P(A et B) = 0.
 * @param space Les résultats possibles, équiprobables.
 * @param a Résultats de l'événement A.
 * @param b Résultats de l'événement B.
 * @param result Reçoit la réponse.
 * @return true si le calcul a réussi, false sinon (set_error).
 */
bool proba_is_disjoint(const tensor_t *space, const tensor_t *a, const tensor_t *b, bool *result)
{
    double both = proba_intersection(space, a, b);

    if (!result){
        set_error("proba_is_disjoint: result is NULL");
        return false;
    }
    if (isnan(both))
        return false;
    *result = both == 0.0;
    return true;
}

/**
 * @brief Probabilité de la réunion de plusieurs événements.
 * @param space Les résultats possibles, équiprobables.
 * @param events Les événements (entre 1 et 64).
 * @param count Leur nombre.
 * @return P(A1 ou ... ou An), ou NaN (set_error).
 */
double proba_union_many(const tensor_t *space, const tensor_t *const *events, size_t count)
{
    return proba_count("proba_union_many", space, events, count, false);
}
