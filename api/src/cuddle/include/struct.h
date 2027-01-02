/**
 * @file
 * @brief Types du module cuddle : colonne typée, dataframe, opérateurs et agrégations.
 */
#ifndef CUDDLE_STRUCT_H
    #define CUDDLE_STRUCT_H
    #include "../../tensor/include/proto.h"

/**
 * @brief Type d'une colonne : un dtype de tensor, ou COL_STRING pour du texte.
 * @note Les dtypes viennent de tensor/include/dtype_list.def (DT_BOOL, DT_UINT8,
 * DT_INT32, DT_INT64, DT_FLOAT32, DT_FLOAT64...) : une colonne numérique est un tenseur de
 * ce dtype, et un dtype ajouté à tensor est disponible ici sans rien changer.
 */
typedef int col_type_t;

/** @brief Type d'une colonne de texte : la valeur qui suit le dernier dtype de torch. */
#define COL_STRING ((col_type_t)DT_COUNT)

/** @brief Opérateur de comparaison d'un filtre, généré depuis cmp_list.def. */
typedef enum cmp_op {
    #define CMP(id, op) DF_##id,
    #include "cmp_list.def"
    #undef CMP
    DF_CMP_COUNT /**< Nombre d'opérateurs. */
} cmp_op_t;

/** @brief Agrégation d'un groupby. */
typedef enum agg_kind {
    AGG_SUM = 0, /**< Somme. */
    AGG_MEAN, /**< Moyenne. */
    AGG_MIN, /**< Minimum. */
    AGG_MAX, /**< Maximum. */
    AGG_COUNT /**< Nombre de valeurs non nulles. */
} agg_kind_t;

/**
 * @brief Colonne : un nom, un type et les valeurs stockées d'un bloc.
 * @note Une colonne numérique ou booléenne est un tenseur 1D contigu de son dtype de nrows éléments,
 * utilisable directement par les fonctions de tensor (values). Une colonne de chaînes est un tableau de
 * nrows pointeurs. valid vaut NULL quand aucune valeur n'est manquante, sinon valid[i] = 0
 * marque une valeur manquante (NaN pour un flottant). Un dataframe sans ligne n'a pas de
 * tenseur (values et strings valent NULL).
 */
typedef struct column {
    char *name; /**< Nom de la colonne. */
    col_type_t type; /**< Type des valeurs. */
    tensor_t *values; /**< Valeurs numériques ou booléennes (NULL pour les chaînes). */
    char **strings; /**< Valeurs de chaînes (NULL sinon). */
    uint8_t *valid; /**< 1 si la valeur est présente, NULL si toutes le sont. */
} column_t;

/** @brief Dataframe : des colonnes de même longueur. */
typedef struct dataframe {
    size_t nrows; /**< Nombre de lignes. */
    size_t ncols; /**< Nombre de colonnes. */
    column_t *cols; /**< Les colonnes. */
} dataframe_t;

#endif
