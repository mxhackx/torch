/**
 * @file
 * @brief Prototypes du module proba : probabilités, combinatoire et lois.
 */
#ifndef PROBA_PROTO_H
    #define PROBA_PROTO_H
    #include "../../tensor/include/proto.h"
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
API double proba_arrangement_repeat(int64_t n, int64_t k);
API double proba_permutation_circular(int64_t n);
API double proba_permutation_repeat(const tensor_t *counts);
API double proba_combination_repeat(int64_t n, int64_t k);
API tensor_t *proba_pascal_triangle(uint64_t n);

/* Événements */
API double proba_symmetric_difference(const tensor_t *space,
                                      const tensor_t *a, const tensor_t *b);
API bool proba_is_disjoint(const tensor_t *space, const tensor_t *a,
                           const tensor_t *b, bool *result);
API double proba_union_many(const tensor_t *space,
                            const tensor_t *const *events, size_t count);
API double proba_intersection_many(const tensor_t *space,
                                   const tensor_t *const *events,
                                   size_t count);
API bool proba_is_mutually_independent(const tensor_t *space,
                                       const tensor_t *const *events,
                                       size_t count, bool *result);
API double proba_total(const tensor_t *priors, const tensor_t *likelihoods);
API tensor_t *proba_bayes_partition(const tensor_t *priors,
                                    const tensor_t *likelihoods);
API double proba_buffon(double length, double spacing);

/* Variables aléatoires discrètes */
API double proba_expectation(const tensor_t *values, const tensor_t *probs);
API double proba_variance(const tensor_t *values, const tensor_t *probs);
API double proba_cdf(const tensor_t *values, const tensor_t *probs, double x);
API double proba_moment(const tensor_t *values, const tensor_t *probs,
                        int64_t order, double center);

/* Lois de probabilité (NaN en cas d'erreur) */
API double proba_bernoulli_pmf(double p, int64_t x);
API double proba_binomial_pmf(double p, int64_t n, int64_t k);
API double proba_poisson_pmf(double lambda, int64_t k);
API double proba_uniform_pdf(double x, double a, double b);
API double proba_normal_pdf(double x, double mu, double sigma);
API double proba_normal_cdf(double x, double mu, double sigma);
API double proba_binomial_cdf(double p, int64_t n, int64_t k);
API double proba_poisson_cdf(double lambda, int64_t k);
API double proba_hypergeometric_pmf(int64_t total, int64_t marked,
                                    int64_t draws, int64_t k);
API double proba_hypergeometric_cdf(int64_t total, int64_t marked,
                                    int64_t draws, int64_t k);
API double proba_uniform_cdf(double x, double a, double b);
API double proba_cauchy_pdf(double x, double x0, double gamma);
API double proba_cauchy_cdf(double x, double x0, double gamma);
API double proba_normal_ppf(double p, double mu, double sigma);
API double proba_student_pdf(double t, double df);
API double proba_student_cdf(double t, double df);
API double proba_student_ppf(double p, double df);
API double proba_chi2_pdf(double x, double df);
API double proba_chi2_cdf(double x, double df);
API double proba_chi2_ppf(double p, double df);
API double proba_chebyshev_bound(double std, double epsilon);

/* Ajustement d'une loi à des données */
API bool proba_fit_binomial(const tensor_t *values, const tensor_t *counts,
                            int64_t n, double *p, tensor_t **expected);
API bool proba_fit_poisson(const tensor_t *values, const tensor_t *counts,
                           double *lambda, tensor_t **expected);
API bool proba_fit_normal(const tensor_t *edges, const tensor_t *counts,
                          double *mu, double *sigma, tensor_t **expected);

/* Internes, sans API */

/* Fonction gamma incomplète régularisée P(a, x), a > 0, x >= 0 (NaN sinon) */
double proba_gamma_inc(double a, double x);
/* Fonction bêta incomplète régularisée I_x(a, b), a et b > 0, x dans [0, 1] (NaN sinon) */
double proba_beta_inc(double a, double b, double x);
/* Cherche x >= 0 tel que f(x, param) = target, f monotone (décroissante si decreasing) */
double proba_invert(double (*f)(double x, double param), double param, double target,
                    bool decreasing);
/* Copie un tenseur non vide en float64 contigu ; n reçoit son nombre d'éléments (à libérer) */
tensor_t *proba_load(const char *caller, const tensor_t *t, size_t *n);
/* Vérifie des probabilités : chacune dans [0, 1], de somme 1 */
bool proba_check_distribution(const char *caller, const double *p, size_t n);
/* Probabilité, par comptage dans l'espace, d'être dans tous (all) ou au moins un événement */
double proba_count(const char *caller, const tensor_t *space, const tensor_t *const *events,
                   size_t count, bool all);

#endif
