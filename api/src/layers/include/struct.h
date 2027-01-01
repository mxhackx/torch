/**
 * @file
 * @brief Types du module layers : couche, famille et mode.
 */
#ifndef LAYERS_STRUCT_H
    #define LAYERS_STRUCT_H
    #include "../../autograd/include/proto.h"

/** @brief Nombre maximal d'hyperparamètres d'une couche. */
#define LAYER_MAX_HYPER 8

/** @brief Famille d'une couche : elle fixe le moteur du forward. */
typedef enum layer_family {
    LAYER_STATELESS = 0, /**< Sans paramètre. */
    LAYER_LEARNED, /**< Poids appris. */
    LAYER_NORM, /**< Normalisation. */
    LAYER_RECURRENT, /**< Récurrente. */
    LAYER_ATTENTION, /**< Attention multi-têtes. */
    LAYER_CONV, /**< Convolution (module cnn). */
    LAYER_POOL /**< Pooling ou rééchantillonnage (module cnn). */
} layer_family_t;

/** @brief Couche, générée depuis layer_all_list.def (couches de base et cnn). */
typedef enum layer_kind {
    #define LAYER_OP(family, name, id, nparams, nbuffers, args) LAYER_##id,
    #include "layer_all_list.def"
    #undef LAYER_OP
    LAYER_COUNT /**< Nombre de couches : sert à valider. */
} layer_kind_t;

/**
 * @brief Couche : ses paramètres, ses tampons et ses hyperparamètres.
 * @note Proposition de départ, à ajuster. params est rangé dans l'ordre de la
 * couche (poids puis biais pour linear) ; buffers contient les tenseurs sans gradient
 * (moyenne et variance mobiles) ; training active dropout et les statistiques de lot.
 */
typedef struct layer {
    layer_kind_t kind; /**< Type de couche. */
    autograd_node_t **params; /**< Paramètres appris (feuilles requires_grad). */
    size_t nparams; /**< Nombre de paramètres. */
    tensor_t **buffers; /**< Tampons sans gradient. */
    size_t nbuffers; /**< Nombre de tampons. */
    double hyper[LAYER_MAX_HYPER]; /**< Hyperparamètres, dans l'ordre du .def. */
    bool training; /**< Mode entraînement (true) ou évaluation (false). */
} layer_t;

#endif
