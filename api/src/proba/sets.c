/**
 * @file
 * @brief Probabilités sur des ensembles : fréquence, complément, intersection, réunion, conditionnelle.
 */
#include "main.h"

/**
 * @brief Fréquence d'une valeur dans des données.
 * @param data Les observations, non vides.
 * @param x La valeur cherchée.
 * @return Le nombre d'observations égales à x divisé par leur nombre, ou NaN (set_error).
 */
double proba_probability(const tensor_t *data, double x)
{
    tensor_t *d;
    const double *v;
    size_t n = 0;
    size_t hits = 0;

    d = proba_load("proba_probability", data, &n);
    if (!d)
        return NAN;
    v = tensor_data(d);
    for (size_t i = 0; i < n; i++)
        hits += v[i] == x;
    tensor_release(d);
    return (double)hits / (double)n;
}

/**
 * @brief Probabilité de l'événement contraire : 1 moins la fréquence de x.
 * @param data Les observations, non vides.
 * @param x La valeur cherchée.
 * @return 1 - P(x), ou NaN (set_error).
 */
double proba_complement(const tensor_t *data, double x)
{
    return 1.0 - proba_probability(data, x);
}

/**
 * @brief Probabilité de l'intersection de deux événements.
 * @param space Les résultats possibles, équiprobables.
 * @param a Résultats de l'événement A.
 * @param b Résultats de l'événement B.
 * @return P(A et B), ou NaN (set_error).
 */
double proba_intersection(const tensor_t *space, const tensor_t *a, const tensor_t *b)
{
    const tensor_t *events[2] = {a, b};

    return proba_count("proba_intersection", space, events, 2, true);
}

/**
 * @brief Probabilité de la réunion de deux événements.
 * @param space Les résultats possibles, équiprobables.
 * @param a Résultats de l'événement A.
 * @param b Résultats de l'événement B.
 * @return P(A ou B), ou NaN (set_error).
 */
double proba_union(const tensor_t *space, const tensor_t *a, const tensor_t *b)
{
    const tensor_t *events[2] = {a, b};

    return proba_count("proba_union", space, events, 2, false);
}

/**
 * @brief Probabilité conditionnelle P(A | B) = P(A et B) / P(B).
 * @param space Les résultats possibles, équiprobables.
 * @param a Résultats de l'événement A.
 * @param b Résultats de l'événement B, de probabilité non nulle.
 * @return P(A | B), ou NaN (set_error).
 */
double proba_conditional(const tensor_t *space, const tensor_t *a, const tensor_t *b)
{
    const tensor_t *both[2] = {a, b};
    double pb = proba_count("proba_conditional", space, &b, 1, true);

    if (isnan(pb))
        return NAN;
    if (pb == 0.0){
        set_error("proba_conditional: P(B) is 0, the conditional probability is undefined");
        return NAN;
    }
    return proba_count("proba_conditional", space, both, 2, true) / pb;
}
