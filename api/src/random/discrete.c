/**
 * @file
 * @brief Lois discrètes : Bernoulli, binomiale et Poisson (résultat int64).
 */
#include <math.h>
#include "main.h"

/** @brief Plus grand lambda accepté par random_poisson (le coût est en O(lambda)). */
#define POISSON_MAX_LAMBDA 1e7

/**
 * @brief Tire 1 avec la probabilité p, sinon 0.
 *
 * @param unused Ignoré.
 * @param p Probabilité de succès.
 * @return 0 ou 1.
 */
static int64_t bernoulli_value(int64_t unused, double p)
{
    (void)unused;
    return random_next_double() < p;
}

/**
 * @brief Tire le nombre de succès parmi n essais.
 *
 * @param n Nombre d'essais.
 * @param p Probabilité de succès d'un essai.
 * @return Un entier de 0 à n.
 * @note Saute de succès en succès par des écarts géométriques : le coût est
 * proportionnel à n * min(p, 1 - p), non à n. La loi est exacte.
 */
static int64_t binomial_value(int64_t n, double p)
{
    bool flip = p > 0.5;
    double q = flip ? 1.0 - p : p;
    double log_fail;
    double pos = 0;
    int64_t count = 0;

    if (n == 0 || p == 0.0 || p == 1.0)
        return p == 1.0 ? n : 0;
    log_fail = log1p(-q);
    while (1){
        pos += floor(log(1.0 - random_next_double()) / log_fail) + 1.0;
        if (pos > (double)n)
            break;
        count++;
    }
    return flip ? n - count : count;
}

/**
 * @brief Tire une valeur de la loi de Poisson.
 *
 * @param unused Ignoré.
 * @param lambda Moyenne, positive ou nulle.
 * @return Un entier positif ou nul.
 * @note Méthode de Knuth, appliquée par tranches de 30 : une somme de lois de
 * Poisson de moyennes lambda_i est une loi de Poisson de moyenne leur somme,
 * et exp(-30) ne s'annule pas en double.
 */
static int64_t poisson_value(int64_t unused, double lambda)
{
    int64_t total = 0;
    double step;
    double limit;
    double prod;
    int64_t k;

    (void)unused;
    while (lambda > 0){
        step = lambda < 30.0 ? lambda : 30.0;
        lambda -= step;
        limit = exp(-step);
        prod = 1.0;
        k = 0;
        do {
            k++;
            prod *= random_next_double();
        } while (prod > limit);
        total += k - 1;
    }
    return total;
}

/**
 * @brief Crée un tenseur int64 rempli par un générateur.
 *
 * @param ndim Nombre de dimensions.
 * @param shape Taille de chaque dimension.
 * @param gen Générateur appelé pour chaque élément.
 * @param n Premier paramètre passé à gen.
 * @param p Second paramètre passé à gen.
 * @return Un nouveau tenseur, ou NULL en cas d'échec.
 */
static tensor_t *fill_int(uint8_t ndim, const uint64_t *shape,
    int64_t (*gen)(int64_t, double), int64_t n, double p)
{
    tensor_t *tensor = tensor_new(ndim, shape, DT_INT64);
    char *data;
    size_t numel;

    if (!tensor)
        return NULL;
    data = tensor_data(tensor);
    numel = tensor_numel(tensor);
    for (size_t i = 0; i < numel; i++)
        tensor_store_value(data + i * sizeof(int64_t), DT_INT64, gen(n, p), 0.0);
    return tensor;
}

/**
 * @brief Crée un tenseur de tirages de Bernoulli (0 ou 1, en int64).
 *
 * @param ndim Nombre de dimensions.
 * @param shape Taille de chaque dimension.
 * @param p Probabilité de 1, entre 0 et 1.
 * @return Un nouveau tenseur, ou NULL en cas d'échec.
 */
tensor_t *random_bernoulli(uint8_t ndim, const uint64_t *shape, double p)
{
    if (!(p >= 0.0 && p <= 1.0)){
        set_error("random_bernoulli: p (%g) must be between 0 and 1", p);
        return NULL;
    }
    return fill_int(ndim, shape, bernoulli_value, 0, p);
}

/**
 * @brief Crée un tenseur de tirages binomiaux (int64).
 *
 * @param ndim Nombre de dimensions.
 * @param shape Taille de chaque dimension.
 * @param n Nombre d'essais, positif ou nul.
 * @param p Probabilité de succès d'un essai, entre 0 et 1.
 * @return Un nouveau tenseur, ou NULL en cas d'échec.
 * @note n doit tenir dans un double sans perte (jusqu'à 2^53).
 */
tensor_t *random_binomial(uint8_t ndim, const uint64_t *shape, int64_t n, double p)
{
    if (n < 0 || n > (1LL << 53)){
        set_error("random_binomial: n (%lld) must be between 0 and 2^53", (long long)n);
        return NULL;
    }
    if (!(p >= 0.0 && p <= 1.0)){
        set_error("random_binomial: p (%g) must be between 0 and 1", p);
        return NULL;
    }
    return fill_int(ndim, shape, binomial_value, n, p);
}

/**
 * @brief Crée un tenseur de tirages de Poisson (int64).
 *
 * @param ndim Nombre de dimensions.
 * @param shape Taille de chaque dimension.
 * @param lambda Moyenne, entre 0 et 1e7.
 * @return Un nouveau tenseur, ou NULL en cas d'échec.
 * @note Le coût d'un tirage est proportionnel à lambda, d'où la borne.
 */
tensor_t *random_poisson(uint8_t ndim, const uint64_t *shape, double lambda)
{
    if (!(lambda >= 0.0 && lambda <= POISSON_MAX_LAMBDA)){
        set_error("random_poisson: lambda (%g) must be between 0 and %g",
            lambda, POISSON_MAX_LAMBDA);
        return NULL;
    }
    return fill_int(ndim, shape, poisson_value, 0, lambda);
}
