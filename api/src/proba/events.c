/**
 * @file
 * @brief Événements multiples : intersection, indépendance mutuelle, probabilités totales, Buffon.
 */
#include "main.h"

/** @brief Nombre maximal d'événements pour tester l'indépendance mutuelle (2^n sous-ensembles). */
#define EVENTS_MAX_MUTUAL 16

/**
 * @brief Probabilité de l'intersection de plusieurs événements.
 * @param space Les résultats possibles, équiprobables.
 * @param events Les événements (entre 1 et 64).
 * @param count Leur nombre.
 * @return P(A1 et ... et An), ou NaN (set_error).
 */
double proba_intersection_many(const tensor_t *space, const tensor_t *const *events, size_t count)
{
    return proba_count("proba_intersection_many", space, events, count, true);
}

/**
 * @brief Vérifie la règle du produit pour un sous-ensemble d'événements.
 * @param space Les résultats possibles.
 * @param events Les événements.
 * @param count Nombre d'événements.
 * @param mask Bits des événements du sous-ensemble (au moins deux).
 * @param probs Probabilités de chaque événement.
 * @return 1 si P(intersection) = produit des P, 0 sinon, -1 en cas d'erreur.
 */
static int product_rule(const tensor_t *space, const tensor_t *const *events, size_t count,
                        unsigned mask, const double *probs)
{
    const tensor_t *chosen[EVENTS_MAX_MUTUAL];
    size_t k = 0;
    double product = 1.0;
    double both;

    for (size_t i = 0; i < count; i++){
        if (!(mask >> i & 1u))
            continue;
        chosen[k++] = events[i];
        product *= probs[i];
    }
    both = proba_count("proba_is_mutually_independent", space, chosen, k, true);
    if (isnan(both))
        return -1;
    return fabs(both - product) <= 1e-12;
}

/**
 * @brief Dit si des événements sont mutuellement indépendants.
 * @param space Les résultats possibles, équiprobables.
 * @param events Les événements (entre 2 et 16).
 * @param count Leur nombre.
 * @param result Reçoit la réponse.
 * @return true si le calcul a réussi, false sinon (set_error).
 * @note Il faut que la règle du produit tienne pour chaque sous-ensemble d'au
 * moins deux événements : 2^count - count - 1 vérifications.
 */
bool proba_is_mutually_independent(const tensor_t *space, const tensor_t *const *events,
                                   size_t count, bool *result)
{
    double probs[EVENTS_MAX_MUTUAL];
    int ok;

    if (!result || !events || count < 2 || count > EVENTS_MAX_MUTUAL){
        set_error("proba_is_mutually_independent: result must not be NULL and the number of events must be between 2 and %d, got %zu",
                  EVENTS_MAX_MUTUAL, count);
        return false;
    }
    for (size_t i = 0; i < count; i++){
        probs[i] = proba_count("proba_is_mutually_independent", space, &events[i], 1, true);
        if (isnan(probs[i]))
            return false;
    }
    *result = true;
    for (unsigned mask = 3; mask < (1u << count); mask++){
        if (__builtin_popcount(mask) < 2)
            continue;
        ok = product_rule(space, events, count, mask, probs);
        if (ok < 0)
            return false;
        *result = *result && ok;
    }
    return true;
}

/**
 * @brief Probabilité totale : somme de P(Ai) P(B | Ai) sur une partition.
 * @param priors Probabilités P(Ai) de la partition (de somme 1).
 * @param likelihoods Probabilités P(B | Ai), de même taille.
 * @return P(B), ou NaN (set_error).
 */
double proba_total(const tensor_t *priors, const tensor_t *likelihoods)
{
    tensor_t *p;
    tensor_t *l;
    size_t n = 0;
    size_t m = 0;
    double total = NAN;
    bool valid;

    p = proba_load("proba_total", priors, &n);
    l = p ? proba_load("proba_total", likelihoods, &m) : NULL;
    valid = l && proba_check_distribution("proba_total", tensor_data(p), n);
    if (valid && n != m)
        set_error("proba_total: priors and likelihoods must have the same size, got %zu and %zu", n, m);
    else if (valid){
        total = 0.0;
        for (size_t i = 0; i < n; i++)
            total += ((double *)tensor_data(p))[i] * ((double *)tensor_data(l))[i];
    }
    tensor_release(p);
    tensor_release(l);
    return total;
}

/**
 * @brief Probabilités a posteriori P(Ai | B) = P(Ai) P(B | Ai) / P(B).
 * @param priors Probabilités P(Ai) de la partition (de somme 1).
 * @param likelihoods Probabilités P(B | Ai), de même taille, de moyenne pondérée non nulle.
 * @return Un tenseur float64 de même forme que priors, ou NULL (set_error).
 */
tensor_t *proba_bayes_partition(const tensor_t *priors, const tensor_t *likelihoods)
{
    double total = proba_total(priors, likelihoods);
    tensor_t *post;
    tensor_t *l;
    size_t n = 0;

    if (isnan(total))
        return NULL;
    if (total == 0.0){
        set_error("proba_bayes_partition: P(B) is 0, the posterior probabilities are undefined");
        return NULL;
    }
    post = proba_load("proba_bayes_partition", priors, &n);
    l = post ? proba_load("proba_bayes_partition", likelihoods, &n) : NULL;
    for (size_t i = 0; l && i < n; i++)
        ((double *)tensor_data(post))[i] *= ((double *)tensor_data(l))[i] / total;
    tensor_release(l);
    if (!l){
        tensor_release(post);
        return NULL;
    }
    return post;
}

/**
 * @brief Probabilité que l'aiguille de Buffon coupe une ligne.
 * @param length Longueur de l'aiguille, strictement positive.
 * @param spacing Écart entre les lignes, strictement positif.
 * @return 2 l / (pi d) si l <= d, sinon la formule de l'aiguille longue ; NaN (set_error) si invalide.
 */
double proba_buffon(double length, double spacing)
{
    double ratio;

    if (!(length > 0.0) || !(spacing > 0.0) || !isfinite(length) || !isfinite(spacing)){
        set_error("proba_buffon: length and spacing must be positive and finite, got %g and %g",
                  length, spacing);
        return NAN;
    }
    if (length <= spacing)
        return 2.0 * length / (3.14159265358979323846 * spacing);
    ratio = spacing / length;
    return 2.0 / 3.14159265358979323846
           * (length / spacing * (1.0 - sqrt(1.0 - ratio * ratio)) + asin(ratio));
}
