/**
 * @file
 * @brief Prototypes du module proba : probabilités, combinatoire et lois.
 */
#ifndef PROBA_PROTO_H
    #define PROBA_PROTO_H

/* Probabilités sur des ensembles (renvoient NaN en cas d'erreur) */
API double proba_probability(const tensor_t *data, double x);
API double proba_complement(const tensor_t *data, double x);
API double proba_intersection(const tensor_t *space, const tensor_t *a,
                              const tensor_t *b);
API double proba_union(const tensor_t *space, const tensor_t *a,
                       const tensor_t *b);
API double proba_conditional(const tensor_t *space, const tensor_t *a,
                             const tensor_t *b);
API double proba_bayes(const tensor_t *space, const tensor_t *a,
                       const tensor_t *b);
API bool proba_is_independent(const tensor_t *space, const tensor_t *a,
                              const tensor_t *b, bool *result);

/* Combinatoire */
API double proba_factorial(int64_t n);
API double proba_arrangement(int64_t n, int64_t k);
API double proba_combination(int64_t n, int64_t k);

/* Variables aléatoires discrètes */
API double proba_expectation(const tensor_t *values, const tensor_t *probs);
API double proba_variance(const tensor_t *values, const tensor_t *probs);

/* Lois de probabilité (NaN en cas d'erreur) */
API double proba_bernoulli_pmf(double p, int64_t x);
API double proba_binomial_pmf(double p, int64_t n, int64_t k);
API double proba_poisson_pmf(double lambda, int64_t k);
API double proba_uniform_pdf(double a, double b);
API double proba_normal_pdf(double x, double mu, double sigma);
API double proba_normal_cdf(double x, double mu, double sigma);

#endif
