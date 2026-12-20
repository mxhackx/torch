/**
 * @file
 * @brief Types du module stats : résultat d'un test d'hypothèse.
 */
#ifndef STATS_STRUCT_H
    #define STATS_STRUCT_H

/** @brief Résultat d'un test d'hypothèse. */
typedef struct stats_test {
    double statistic; /**< t, z ou chi2 observé. */
    double critical; /**< Seuil au niveau alpha. */
    double p_value; /**< Probabilité critique. */
    double df; /**< Degrés de liberté, 0 pour la loi normale. */
    bool reject; /**< true : H0 rejetée. */
} stats_test_t;

#endif
