/**
 * @file
 * @brief Types du module stats : résultat d'un test, paire de tri, méthode
 * d'interpolation et centre d'un écart.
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

/** @brief Méthode d'interpolation d'un percentile entre deux valeurs voisines. */
typedef enum interp {
    INTERP_LINEAR, /**< x[⌊h⌋] + (h − ⌊h⌋)(x[⌈h⌉] − x[⌊h⌋]). */
    INTERP_LOWER, /**< x[⌊h⌋]. */
    INTERP_HIGHER, /**< x[⌈h⌉]. */
    INTERP_NEAREST, /**< x[arrondi de h], les .5 vers le haut. */
    INTERP_MIDPOINT, /**< (x[⌊h⌋] + x[⌈h⌉]) / 2. */
    INTERP_COUNT /**< Nombre de méthodes : sert à valider. */
} interp_t;

/** @brief Centre autour duquel on mesure un écart. */
typedef enum center {
    CENTER_MEAN = 0, /**< Moyenne de la ligne. */
    CENTER_MEDIAN, /**< Médiane de la ligne. */
    CENTER_MODE, /**< Valeur la plus fréquente de la ligne. */
    CENTER_CUSTOM_VALUE, /**< Valeur fournie par l'appelant. */
    CENTER_COUNT /**< Nombre de centres : sert à valider. */
} center_t;

/** @brief Opération d'un cumul le long d'un axe. */
typedef enum cum {
    CUM_SUM = 0, /**< y_i = x_1 + … + x_i. */
    CUM_PROD, /**< y_i = x_1 · … · x_i. */
    CUM_MAX, /**< Maximum des i premiers éléments. */
    CUM_MIN /**< Minimum des i premiers éléments. */
} cum_t;

#endif
