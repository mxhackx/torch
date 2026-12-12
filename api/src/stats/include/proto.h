/**
 * @file
 * @brief Prototypes du module stats : statistiques, tri, comptage.
 */
#ifndef STATS_PROTO_H
    #define STATS_PROTO_H
    #include "../../tensor/include/main.h"

/*
 * Convention : axis négatif = depuis la fin, comme tensor_sum.
 * method = "linear", "lower", "higher", "midpoint" ou "nearest".
 * center = "mean", "median", "mode" ou "value" (alors value est utilisé).
 */

/* Réductions */
API tensor_t *stats_prod(const tensor_t *t, int axis, bool keepdim);
API tensor_t *stats_average(const tensor_t *t, const tensor_t *weights,
                            int axis, bool keepdim);
API tensor_t *stats_median(const tensor_t *t, int axis, bool keepdim);
API tensor_t *stats_mode(const tensor_t *t, int axis, bool keepdim);
API tensor_t *stats_ptp(const tensor_t *t, int axis, bool keepdim);
API tensor_t *stats_count_nonzero(const tensor_t *t, int axis, bool keepdim);
API tensor_t *stats_any(const tensor_t *t, int axis, bool keepdim);
API tensor_t *stats_all(const tensor_t *t, int axis, bool keepdim);
API tensor_t *stats_logsumexp(const tensor_t *t, int axis, bool keepdim);

/* Position */
API tensor_t *stats_quantile(const tensor_t *t, double q, int axis,
                             bool keepdim, const char *method);
API tensor_t *stats_percentile(const tensor_t *t, double p, int axis,
                               bool keepdim, const char *method);
API tensor_t *stats_quartile(const tensor_t *t, int n, int axis,
                             bool keepdim, const char *method);
API tensor_t *stats_iqr(const tensor_t *t, int axis, bool keepdim,
                        const char *method);
API bool stats_outlier_bounds(const tensor_t *t, double tukey_factor,
                              int axis, tensor_t **lower, tensor_t **upper);

/* Dispersion et forme de la distribution */
API tensor_t *stats_var(const tensor_t *t, int64_t ddof, int axis,
                        bool keepdim);
API tensor_t *stats_std(const tensor_t *t, int64_t ddof, int axis,
                        bool keepdim);
API tensor_t *stats_squared_deviation(const tensor_t *t, int64_t ddof,
                                      const char *center, double value,
                                      int axis, bool keepdim);
API tensor_t *stats_mean_absolute_deviation(const tensor_t *t,
                                            const char *center, double value,
                                            int axis, bool keepdim);
API tensor_t *stats_median_absolute_deviation(const tensor_t *t,
                                              const char *center, double value,
                                              int axis, bool keepdim);
API tensor_t *stats_coefficient_of_variation(const tensor_t *t, int axis,
                                             bool keepdim);
API tensor_t *stats_skew(const tensor_t *t, int axis, bool keepdim);
API tensor_t *stats_kurtosis(const tensor_t *t, int axis, bool keepdim);

/* Cumuls (la forme est conservée) */
API tensor_t *stats_cumsum(const tensor_t *t, int axis);
API tensor_t *stats_cumprod(const tensor_t *t, int axis);
API tensor_t *stats_cummax(const tensor_t *t, int axis);
API tensor_t *stats_cummin(const tensor_t *t, int axis);

/* Tri et sélection */
API tensor_t *stats_sort(const tensor_t *t, int axis, bool descending);
API tensor_t *stats_argsort(const tensor_t *t, int axis, bool descending);
API bool stats_topk(const tensor_t *t, int64_t k, int axis, bool largest,
                    tensor_t **values, tensor_t **indices);
API bool stats_unique(const tensor_t *t, tensor_t **values,
                      tensor_t **counts);
API tensor_t *stats_searchsorted(const tensor_t *sorted,
                                 const tensor_t *values, bool right);

/* Comptage */
API tensor_t *stats_bincount(const tensor_t *t, const tensor_t *weights,
                             uint64_t minlength);
API bool stats_histogram(const tensor_t *t, uint64_t bins, double min,
                         double max, tensor_t **counts, tensor_t **edges);

/* Relations entre variables */
API tensor_t *stats_cov(const tensor_t *x, const tensor_t *y, int64_t ddof);
API tensor_t *stats_pearson(const tensor_t *x, const tensor_t *y);
API tensor_t *stats_cov_matrix(const tensor_t *t, bool rowvar, int64_t ddof);
API tensor_t *stats_corrcoef(const tensor_t *t, bool rowvar);

/* Normalisation */
API tensor_t *stats_zscore(const tensor_t *t, int64_t ddof, int axis);
API tensor_t *stats_zscore_value(const tensor_t *t, double x);
API tensor_t *stats_robust_scale(const tensor_t *t, int axis);
API tensor_t *stats_mean_scale(const tensor_t *t, int axis);
API tensor_t *stats_minmax_scale(const tensor_t *t, int axis);
API tensor_t *stats_normalize(const tensor_t *t, double p, int axis);

#endif
