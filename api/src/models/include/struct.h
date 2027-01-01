/**
 * @file
 * @brief Types du module models : modèle, famille et attributs appris.
 */
#ifndef MODELS_STRUCT_H
    #define MODELS_STRUCT_H
    #include "../../tensor/include/proto.h"

/** @brief Nombre maximal d'hyperparamètres d'un modèle. */
#define MODEL_MAX_HYPER 8

/** @brief Nombre maximal de tenseurs appris par modèle. */
#define MODEL_MAX_ATTRS 8

/** @brief Famille d'un modèle : elle fixe les fonctions disponibles. */
typedef enum model_family {
    MODEL_REGRESSOR = 0, /**< Prédit une valeur continue. */
    MODEL_CLASSIFIER, /**< Prédit une classe. */
    MODEL_CLUSTER, /**< Regroupe sans étiquettes. */
    MODEL_TRANSFORM /**< Transforme les données (réduction de dimension). */
} model_family_t;

/** @brief Modèle, généré depuis model_op_list.def. */
typedef enum model_kind {
    #define MODEL_OP(family, name, id, args) MODEL_##id,
    #include "model_op_list.def"
    #undef MODEL_OP
    MODEL_COUNT /**< Nombre de modèles : sert à valider. */
} model_kind_t;

/**
 * @brief Modèle : ses hyperparamètres et ce qu'il a appris.
 * @note Proposition de départ, à ajuster. Tout ce qui est appris est un tenseur, dans
 * l'ordre fixé par le modèle (linéaire : coef puis intercept ; k-means : centres ;
 * arbre : caractéristique, seuil, fils gauche, fils droit, valeur de chaque nœud ;
 * PCA : moyenne, composantes, variances). model_attr les retrouve par leur nom.
 */
typedef struct model {
    model_kind_t kind; /**< Algorithme. */
    double hyper[MODEL_MAX_HYPER]; /**< Hyperparamètres, dans l'ordre du .def. */
    tensor_t *attrs[MODEL_MAX_ATTRS]; /**< Attributs appris, NULL avant fit. */
    size_t nattrs; /**< Nombre d'attributs appris. */
    uint64_t n_features; /**< Nombre de colonnes vues par fit. */
    bool fitted; /**< Vrai après un fit réussi. */
} model_t;

#endif
