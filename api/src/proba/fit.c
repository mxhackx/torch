/**
 * @file
 * @brief Ajustement de lois binomiale et de Poisson à des données groupées.
 */
#include "main.h"

/**
 * @brief Somme des effectifs, en vérifiant qu'aucun n'est négatif.
 * @param caller Nom de la fonction publique.
 * @param c Les effectifs (float64).
 * @param total Reçoit leur somme.
 * @return true si aucun effectif n'est négatif, false sinon (set_error).
 */
static bool counts_total(const char *caller, const tensor_t *c, double *total)
{
    const double *d = tensor_data((tensor_t *)c);

    *total = 0.0;
    for (size_t i = 0; i < tensor_numel(c); i++){
        if (!(d[i] >= 0.0)){
            set_error("%s: counts must not be negative, got %g at index %zu", caller, d[i], i);
            return false;
        }
        *total += d[i];
    }
    return true;
}

/**
 * @brief Charge des valeurs et leurs effectifs, de même taille, effectifs positifs.
 * @param caller Nom de la fonction publique.
 * @param values Les valeurs observées.
 * @param counts Leurs effectifs.
 * @param v Reçoit la copie float64 des valeurs.
 * @param c Reçoit la copie float64 des effectifs.
 * @return true si valides (rien à libérer sinon), false sinon (set_error).
 */
static bool load_counts(const char *caller, const tensor_t *values, const tensor_t *counts,
                        tensor_t **v, tensor_t **c)
{
    size_t n = 0;
    size_t m = 0;
    double total = 0.0;

    *v = proba_load(caller, values, &n);
    *c = *v ? proba_load(caller, counts, &m) : NULL;
    if (*c && n != m)
        set_error("%s: values and counts must have the same size, got %zu and %zu", caller, n, m);
    else if (*c && counts_total(caller, *c, &total) && total > 0.0)
        return true;
    else if (*c && total == 0.0)
        set_error("%s: the counts must not all be zero", caller);
    tensor_release(*v);
    tensor_release(*c);
    return false;
}

/**
 * @brief Somme pondérée : total des effectifs et total des valeurs fois effectifs.
 * @param v Les valeurs.
 * @param c Les effectifs.
 * @param total Reçoit la somme des effectifs.
 * @return La somme des valeurs fois effectifs.
 */
static double weighted(const tensor_t *v, const tensor_t *c, double *total)
{
    double sum = 0.0;

    *total = 0.0;
    for (size_t i = 0; i < tensor_numel(v); i++){
        sum += ((const double *)tensor_data((tensor_t *)v))[i]
               * ((const double *)tensor_data((tensor_t *)c))[i];
        *total += ((const double *)tensor_data((tensor_t *)c))[i];
    }
    return sum;
}

/**
 * @brief Construit les effectifs théoriques d'une loi discrète aux valeurs observées.
 * @param v Les valeurs.
 * @param total Effectif total.
 * @param p Probabilité de succès (binomiale) ou lambda (Poisson).
 * @param n Nombre d'épreuves (binomiale), ou négatif pour Poisson.
 * @return Le tenseur float64 des effectifs attendus, ou NULL.
 */
static tensor_t *expected_counts(const tensor_t *v, double total, double p, int64_t n)
{
    uint64_t shape = tensor_numel(v);
    tensor_t *out = tensor_zeros(1, &shape, DT_FLOAT64);

    for (size_t i = 0; out && i < shape; i++){
        int64_t k = (int64_t)((const double *)tensor_data((tensor_t *)v))[i];

        ((double *)tensor_data(out))[i] = total * (n >= 0 ? proba_binomial_pmf(p, n, k)
                                                          : proba_poisson_pmf(p, k));
    }
    return out;
}

/**
 * @brief Ajuste une loi binomiale B(n, p) à des données groupées.
 * @param values Les nombres de succès observés.
 * @param counts Leurs effectifs.
 * @param n Nombre d'épreuves de la loi, strictement positif.
 * @param p Reçoit l'estimation p = somme(k effectif) / (n somme(effectif)).
 * @param expected Reçoit les effectifs théoriques (tenseur float64 à libérer), ou NULL.
 * @return true en cas de succès, false sinon (set_error).
 */
bool proba_fit_binomial(const tensor_t *values, const tensor_t *counts, int64_t n, double *p,
                        tensor_t **expected)
{
    tensor_t *v;
    tensor_t *c;
    double total;
    double phat;

    if (!p || n <= 0){
        set_error("proba_fit_binomial: p must not be NULL and n must be positive, got n=%" PRId64, n);
        return false;
    }
    if (!load_counts("proba_fit_binomial", values, counts, &v, &c))
        return false;
    phat = weighted(v, c, &total) / ((double)n * total);
    if (phat > 1.0){
        set_error("proba_fit_binomial: the observed values exceed n=%" PRId64 " (estimated p = %g)", n, phat);
        tensor_release(v);
        tensor_release(c);
        return false;
    }
    *p = phat;
    if (expected)
        *expected = expected_counts(v, total, phat, n);
    tensor_release(v);
    tensor_release(c);
    return !expected || *expected;
}

/**
 * @brief Ajuste une loi de Poisson à des données groupées.
 * @param values Les nombres d'événements observés.
 * @param counts Leurs effectifs.
 * @param lambda Reçoit l'estimation, la moyenne des observations.
 * @param expected Reçoit les effectifs théoriques (tenseur float64 à libérer), ou NULL.
 * @return true en cas de succès, false sinon (set_error).
 */
bool proba_fit_poisson(const tensor_t *values, const tensor_t *counts, double *lambda,
                       tensor_t **expected)
{
    tensor_t *v;
    tensor_t *c;
    double total;

    if (!lambda){
        set_error("proba_fit_poisson: lambda must not be NULL");
        return false;
    }
    if (!load_counts("proba_fit_poisson", values, counts, &v, &c))
        return false;
    *lambda = weighted(v, c, &total) / total;
    if (expected)
        *expected = expected_counts(v, total, *lambda, -1);
    tensor_release(v);
    tensor_release(c);
    return !expected || *expected;
}
