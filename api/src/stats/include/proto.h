/**
 * @file
 * @brief Prototypes du module stats : statistiques, tri, comptage, inférence.
 */
#ifndef STATS_PROTO_H
    #define STATS_PROTO_H
    #include "struct.h"

/*
 * Convention : axis négatif = depuis la fin, comme tensor_sum.
 * keepdim = true : la dimension réduite reste, avec la taille 1 ;
 * sinon elle disparaît. Ex. (3, 4) réduit sur l'axe 1 : (3, 1) ou (3).
 * method : interp_t (INTERP_LINEAR, LOWER, HIGHER, NEAREST ou MIDPOINT).
 * center : center_t (CENTER_MEAN, MEDIAN, MODE ou CUSTOM_VALUE, alors value est
 * utilisé).
 */

/**
 * @name Outils internes (sort_cmp.c, sort_rows.c, center.c, axis.c, weights.c, moment.c)
 * @{
 */
int stats_cmp_i64(const void *a, const void *b);
int stats_cmp_f64(const void *a, const void *b);
int stats_cmp_pair_i(const void *a, const void *b);
int stats_cmp_pair_f(const void *a, const void *b);
tensor_t *stats_axis_last(const tensor_t *tensor, int axis);
tensor_t *stats_axis_back(const tensor_t *last, int axis);
/** @brief x − c, c = centre diffusé sur l'axe (valide tenseur, axe, centre). */
tensor_t *stats_sub_center(const char *caller, const tensor_t *tensor,
                           center_t center, double value, int *axis);
/** @brief Interne : tenseur utilisable et axe dans [-ndim, ndim[, l'axe est normalisé en positif. */
bool stats_check_axis(const char *caller, const tensor_t *tensor, int *axis);
/** @brief Interne : Σ t·w et Σ w, poids diffusés vers la shape du produit (num et den à libérer). */
bool stats_weighted_sums(const char *caller, const tensor_t *tensor,
                         const tensor_t *weights, int axis, bool keepdim,
                         tensor_t **num, tensor_t **den);
/** @brief Interne : moyenne pondérée, ou simple si weights est NULL ; caller nomme la fonction dans les erreurs. */
tensor_t *stats_weighted_mean(const char *caller, const tensor_t *tensor,
                              const tensor_t *weights, int axis, bool keepdim);
/** @brief Interne : tensor converti en float64 s'il ne l'est pas ; le consomme. */
tensor_t *stats_to_float(tensor_t *tensor);
/** @brief Interne : stats_moment dont caller nomme la fonction dans les erreurs. */
tensor_t *stats_moment_as(const char *caller, const tensor_t *tensor,
                          const tensor_t *weights, int64_t order,
                          center_t center, double value, int axis,
                          bool keepdim);
/** @brief Interne : vrai si un élément du tenseur flottant est nul. */
bool stats_has_zero(const tensor_t *tensor);
/** @} */

/* ====================================================================
 * IMPLÉMENTÉ
 * ==================================================================== */

/* Réductions */
/** @brief Produit x_1 · x_2 · … · x_n. */
API tensor_t *stats_prod(const tensor_t *tensor, int axis, bool keepdim);
/** @brief Moyenne arithmétique Σ x_i / n (flottants seulement). */
API tensor_t *stats_mean(const tensor_t *tensor, int axis, bool keepdim);
/** @brief Moyenne pondérée Σ w_i x_i / Σ w_i. */
API tensor_t *stats_average(const tensor_t *tensor, const tensor_t *weights,
                            int axis, bool keepdim);
/** @brief Valeur centrale après tri, ou moyenne des deux centrales. */
API tensor_t *stats_median(const tensor_t *tensor, int axis, bool keepdim);
/** @brief Valeur la plus fréquente, la plus petite si égalité. */
API tensor_t *stats_mode(const tensor_t *tensor, int axis, bool keepdim);
/** @brief Vrai si au moins un x_i ≠ 0. */
API tensor_t *stats_any(const tensor_t *tensor, int axis, bool keepdim);
/** @brief Vrai si tous les x_i ≠ 0. */
API tensor_t *stats_all(const tensor_t *tensor, int axis, bool keepdim);

/* Position */
/**
 * @brief h = (n − 1) q ; linéaire : x[⌊h⌋] + (h − ⌊h⌋)(x[⌊h⌋+1] − x[⌊h⌋]), q
 * dans [0, 1].
 */
API tensor_t *stats_quantile(const tensor_t *tensor, double q, int axis, bool keepdim, interp_t method);
/**
 * @brief Quantile de p / 100, p de 0 à 100. caller (ou NULL) nomme la fonction
 * dans les messages d'erreur.
 */
API tensor_t *stats_percentile(const char *caller, const tensor_t *tensor, double p, int axis,
                               bool keepdim, interp_t method);
/** @brief Quantile de n / 4, n = 1, 2 ou 3. */
API tensor_t *stats_quartile(const tensor_t *tensor, int n, int axis, bool keepdim, interp_t method);
/** @brief Écart interquartile Q3 − Q1. */
API tensor_t *stats_iqr(const tensor_t *tensor, int axis, bool keepdim,
                        interp_t method);
/** @brief Bornes Q1 − k·IQR et Q3 + k·IQR, k = tukey_factor (1,5 d'usage). */
API bool stats_outlier_bounds(const tensor_t *tensor, double tukey_factor,
                              int axis, tensor_t **lower, tensor_t **upper);

/* Dispersion et forme de la distribution */
/** @brief Variance Σ (x_i − x̄)² / (n − ddof). caller (ou NULL) nomme la fonction dans les erreurs. */
API tensor_t *stats_var(const char *caller, const tensor_t *tensor, int64_t ddof,
                        int axis, bool keepdim);
/** @brief Écart-type √var. */
API tensor_t *stats_std(const tensor_t *tensor, int64_t ddof, int axis,
                        bool keepdim);
/** @brief Σ (x_i − c)² / (n − ddof). caller (ou NULL) nomme la fonction dans les erreurs. */
API tensor_t *stats_squared_deviation(const char *caller, const tensor_t *tensor, int64_t ddof,
                                      center_t center, double value,
                                      int axis, bool keepdim);
/** @brief Σ abs(x_i − c) / n. */
API tensor_t *stats_mean_absolute_deviation(const tensor_t *tensor, center_t center, double value, int axis, bool keepdim);
/** @brief Médiane des abs(x_i − c). */
API tensor_t *stats_median_absolute_deviation(const tensor_t *tensor, center_t center, double value, int axis, bool keepdim);
/** @brief σ / x̄. */
API tensor_t *stats_coefficient_of_variation(const tensor_t *tensor, int axis,
                                             bool keepdim);

/* Tri et sélection */
/** @brief Valeurs triées, descending inverse l'ordre. */
API tensor_t *stats_sort(const tensor_t *tensor, int axis, bool descending);
/** @brief Indices qui trient les valeurs. */
API tensor_t *stats_argsort(const tensor_t *tensor, int axis, bool descending);

/* Normalisation */
/** @brief (x_i − médiane) / IQR. */
API tensor_t *stats_robust_scale(const tensor_t *tensor, int axis);

/* Fisher, erreurs standard, classes, étendue et normalisations */
/** @brief ½ ln((1 + r) / (1 − r)). */
API double stats_fisher_z(double r);
/** @brief tanh(z). */
API double stats_fisher_z_inverse(double z);
/**
 * @brief std / √n, multiplié par √((N − n) / (N − 1)) si population = N > 0.
 */
API double stats_se_mean(double std, uint64_t n, uint64_t population);
/** @brief √(p(1 − p) / n), même correction que stats_se_mean. */
API double stats_se_freq(double p, uint64_t n, uint64_t population);
/** @brief Centres (e_i + e_(i+1)) / 2. */
API tensor_t *stats_class_centers(const tensor_t *edges);
/** @brief Étendue max − min. */
API tensor_t *stats_ptp(const tensor_t *tensor, int axis, bool keepdim);
/** @brief Nombre de x_i ≠ 0. */
API tensor_t *stats_count_nonzero(const tensor_t *tensor, int axis, bool keepdim);
/** @brief (x_i − x̄) / σ. */
API tensor_t *stats_zscore(const tensor_t *tensor, int64_t ddof, int axis);
/** @brief (x − x̄) / σ pour une valeur x donnée, diffusée contre la moyenne. */
API tensor_t *stats_zscore_value(const tensor_t *tensor, int64_t ddof, int axis,
                                 const tensor_t *value);
/** @brief (x_i − x̄) / (max − min). */
API tensor_t *stats_mean_scale(const tensor_t *tensor, int axis);
/** @brief (x_i − min) / (max − min). */
API tensor_t *stats_minmax_scale(const tensor_t *tensor, int axis);

/* Moyennes pondérées, moments, cumuls et couples de variables */
/** @brief Moyenne géométrique exp(Σ w_i ln x_i / Σ w_i), x_i > 0. */
API tensor_t *stats_gmean(const tensor_t *tensor, const tensor_t *weights,
                          int axis, bool keepdim);
/** @brief Moyenne harmonique Σ w_i / Σ (w_i / x_i), x_i > 0. */
API tensor_t *stats_hmean(const tensor_t *tensor, const tensor_t *weights,
                          int axis, bool keepdim);
/** @brief Moyenne quadratique √(Σ w_i x_i² / Σ w_i). */
API tensor_t *stats_qmean(const tensor_t *tensor, const tensor_t *weights,
                          int axis, bool keepdim);
/** @brief Variance pondérée Σ w_i (x_i − x̄)² / (Σ w_i − ddof). */
API tensor_t *stats_weighted_var(const tensor_t *tensor, const tensor_t *weights,
                                 int64_t ddof, int axis, bool keepdim);
/** @brief Moment d'ordre order autour de c : Σ w_i (x_i − c)^order / Σ w_i. */
API tensor_t *stats_moment(const tensor_t *tensor, const tensor_t *weights,
                           int64_t order, center_t center, double value,
                           int axis, bool keepdim);
/** @brief Asymétrie m_3 / m_2^1,5, avec m_k = Σ (x_i − x̄)^k / n. */
API tensor_t *stats_skew(const tensor_t *tensor, int axis, bool keepdim);
/** @brief Aplatissement m_4 / m_2² − 3. */
API tensor_t *stats_kurtosis(const tensor_t *tensor, int axis, bool keepdim);
/** @brief y_i = x_1 + … + x_i. */
API tensor_t *stats_cumsum(const tensor_t *tensor, int axis);
/** @brief y_i = x_1 · … · x_i. */
API tensor_t *stats_cumprod(const tensor_t *tensor, int axis);
/** @brief Maximum des i premiers éléments. */
API tensor_t *stats_cummax(const tensor_t *tensor, int axis);
/** @brief Minimum des i premiers éléments. */
API tensor_t *stats_cummin(const tensor_t *tensor, int axis);
/** @brief Effectifs cumulés décroissants n_i + n_(i+1) + … + n_dernier. */
API tensor_t *stats_cumsum_desc(const tensor_t *counts, int axis);
/** @brief Covariance Σ (x_i − x̄)(y_i − ȳ) / (n − ddof), deux vecteurs 1D, 0 ≤ ddof < n. */
API tensor_t *stats_cov(const tensor_t *x, const tensor_t *y, int64_t ddof);
/** @brief Corrélation cov(x, y) / (σ_x σ_y), NaN si un vecteur est constant. */
API tensor_t *stats_pearson(const tensor_t *x, const tensor_t *y);
/** @brief slope = cov(x, y) / var(x), intercept = ȳ − slope · x̄ ; refuse un x constant. */
API bool stats_linregress(const tensor_t *x, const tensor_t *y,
                          double *slope, double *intercept);

/* ====================================================================
 * À IMPLÉMENTER, par complexité croissante
 * ==================================================================== */

/*
 * Inférence (niveaux 3 et 4).
 * alternative = "two-sided", "less" ou "greater".
 * population = 0 : population infinie (tirage avec remise).
 * Moyennes et moments : weights = effectifs n_i, NULL si données brutes.
 * Données en classes : tensor = centres des classes.
 */

/* Niveau 1 : formules scalaires et dérivées directes de fonctions existantes */
/** @brief x_i / (Σ abs(x_j)^p)^(1/p). */
API tensor_t *stats_normalize(const tensor_t *tensor, double p, int axis);
/** @brief Fréquences n_i / N. */
API tensor_t *stats_relative_freq(const tensor_t *counts, int axis);
/** @brief Hauteurs d'histogramme n_i / a_i. */
API tensor_t *stats_density(const tensor_t *counts, const tensor_t *edges);
/** @brief m + ln Σ exp(x_i − m), avec m = max (évite le débordement). */
API tensor_t *stats_logsumexp(const tensor_t *tensor, int axis, bool keepdim);

/* Niveau 2 : tri, comptage, classes et matrices */
/** @brief Les k plus grands (largest) ou plus petits, avec leurs indices. */
API bool stats_topk(const tensor_t *tensor, int64_t k, int axis, bool largest,
                    tensor_t **values, tensor_t **indices);
/** @brief Valeurs distinctes triées et leurs effectifs. */
API bool stats_unique(const tensor_t *tensor, tensor_t **values,
                      tensor_t **counts);
/**
 * @brief Indice d'insertion dans sorted ; right : après les valeurs égales,
 * sinon avant.
 */
API tensor_t *stats_searchsorted(const tensor_t *sorted,
                                 const tensor_t *values, bool right);
/**
 * @brief out[j] = somme des poids où x_i = j, entiers positifs, au moins
 * minlength cases.
 */
API tensor_t *stats_bincount(const tensor_t *tensor, const tensor_t *weights,
                             uint64_t minlength);
/**
 * @brief bins classes de largeur (max − min) / bins ; renvoie effectifs et
 * bornes.
 */
API bool stats_histogram(const tensor_t *tensor, uint64_t bins, double min,
                         double max, tensor_t **counts, tensor_t **edges);
/** @brief Effectifs dans les classes [e_i, e_(i+1)), la dernière fermée. */
API tensor_t *stats_histogram_edges(const tensor_t *tensor, const tensor_t *edges);
/** @brief Part des valeurs de sample inférieures ou égales à x. */
API tensor_t *stats_ecdf(const tensor_t *sample, const tensor_t *x);
/**
 * @brief e_k + (qN − F) / n_k · a_k, k = classe du quantile, F = effectif
 * cumulé avant elle.
 */
API double stats_grouped_quantile(const tensor_t *edges,
                                  const tensor_t *counts, double q);
/** @brief Centre de la classe où n_i / a_i est maximal. */
API double stats_grouped_mode(const tensor_t *edges, const tensor_t *counts);
/**
 * @brief C_jk = cov(variable j, variable k) ; rowvar : une variable par
 * ligne.
 */
API tensor_t *stats_cov_matrix(const tensor_t *tensor, bool rowvar, int64_t ddof);
/** @brief R_jk = C_jk / √(C_jj C_kk). */
API tensor_t *stats_corrcoef(const tensor_t *tensor, bool rowvar);
/** @brief Tableau de contingence : n_jk = nombre de couples (x_j, y_k). */
API bool stats_crosstab(const tensor_t *x, const tensor_t *y,
                        tensor_t **table, tensor_t **x_values,
                        tensor_t **y_values);

/* Niveau 3 : intervalles de confiance et tests (demandent les lois normale et de Student) */
/**
 * @brief mean ± c · se ; c = quantile normal si sigma_known, sinon Student à
 * n − 1 ddl.
 */
API bool stats_ci_mean(double mean, double std, uint64_t n, bool sigma_known,
                       uint64_t population, double confidence,
                       double *low, double *high);
/** @brief freq ± z · se ; conservative remplace p par 0,5. */
API bool stats_ci_freq(double freq, uint64_t n, uint64_t population,
                       bool conservative, double confidence,
                       double *low, double *high);
/**
 * @brief (mean − mu0) / (std / √n), loi normale si sigma_known, sinon Student
 * à n − 1 ddl.
 */
API bool stats_test_mean(double mean, double std, uint64_t n, double mu0,
                         bool sigma_known, const char *alternative,
                         double alpha, stats_test_t *out);
/** @brief (freq − p0) / √(p0 (1 − p0) / n). */
API bool stats_test_freq(double freq, uint64_t n, double p0,
                         const char *alternative, double alpha,
                         stats_test_t *out);
/**
 * @brief (m1 − m2) / √(s1²/n1 + s2²/n2) ; petits échantillons : variance
 * commune ((n1−1)s1² + (n2−1)s2²) / (n1 + n2 − 2).
 */
API bool stats_test_two_means(double mean1, double std1, uint64_t n1,
                              double mean2, double std2, uint64_t n2,
                              const char *alternative, double alpha,
                              stats_test_t *out);
/**
 * @brief (f1 − f2) / √(p(1 − p)(1/n1 + 1/n2)), p = (n1 f1 + n2 f2) / (n1 +
 * n2).
 */
API bool stats_test_two_freqs(double freq1, uint64_t n1,
                              double freq2, uint64_t n2,
                              const char *alternative, double alpha,
                              stats_test_t *out);
/** @brief Test rho = 0 : r √(n − 2) / √(1 − r²), Student à n − 2 ddl. */
API bool stats_test_corr_zero(double r, uint64_t n, const char *alternative,
                              double alpha, stats_test_t *out);
/** @brief Test rho = rho0 : (atanh r − atanh rho0) · √(n − 3), loi normale. */
API bool stats_test_corr(double r, uint64_t n, double rho0,
                         const char *alternative, double alpha,
                         stats_test_t *out);
/** @brief tanh(atanh r ± z / √(n − 3)). */
API bool stats_ci_corr(double r, uint64_t n, double confidence,
                       double *low, double *high);
/** @brief Plus petit r significatif : t / √(n − 2 + t²). */
API double stats_critical_r(uint64_t n, double alpha);

/* Niveau 4 : chi-deux et fusion de classes */
/** @brief Σ (O − E)² / E, df = classes − 1 − estimated_params. */
API bool stats_chi2_fit(const tensor_t *observed, const tensor_t *expected,
                        uint64_t estimated_params, double alpha,
                        stats_test_t *out);
/**
 * @brief Σ (O − E)² / E, E = total ligne · total colonne / total, df = (l −
 * 1)(c − 1).
 */
API bool stats_chi2_homogeneity(const tensor_t *table, double alpha,
                                stats_test_t *out);
/** @brief Fusionne les classes voisines jusqu'à E ≥ min_expected. */
API bool stats_merge_classes(const tensor_t *observed,
                             const tensor_t *expected, double min_expected,
                             tensor_t **merged_observed,
                             tensor_t **merged_expected);

#endif
