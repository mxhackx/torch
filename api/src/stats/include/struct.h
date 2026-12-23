/**
 * @file
 * @brief Types du module stats : résultat d'un test d'hypothèse.
 */
#ifndef STATS_STRUCT_H
    #define STATS_STRUCT_H
    #include "../../tensor/include/proto.h"
/** @brief Résultat d'un test d'hypothèse. */
typedef struct stats_test {
    double statistic; /**< t, z ou chi2 observé. */
    double critical; /**< Seuil au niveau alpha. */
    double p_value; /**< Probabilité critique. */
    double df; /**< Degrés de liberté, 0 pour la loi normale. */
    bool reject; /**< true : H0 rejetée. */
} stats_test_t;


/** @brief Une valeur d'une ligne et sa position d'origine, pour trier avec les indices. */
typedef struct stats_pair {
    int64_t index; /**< Position d'origine dans la ligne. */
    union {
        int64_t i; /**< Valeur d'un entier ou d'un bool. */
        double f; /**< Valeur d'un flottant. */
    } key; /**< Valeur utilisée pour comparer. */
} stats_pair_t;

typedef enum interp {
    INTERP_LINEAR,
    INTERP_LOWER,
    INTERP_HIGHER,
    INTERP_NEAREST,
    INTERP_MIDPOINT,
    INTERP_COUNT
} interp_t;

#endif
