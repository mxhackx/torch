/**
 * @file
 * @brief Types du module optim : optimiseur, famille et terme de mise à jour.
 */
#ifndef OPTIM_STRUCT_H
    #define OPTIM_STRUCT_H
    #include "../../autograd/include/proto.h"

/** @brief Nombre maximal de tenseurs d'état par paramètre. */
#define OPTIM_MAX_STATE 4

/** @brief Nombre maximal d'hyperparamètres d'un optimiseur. */
#define OPTIM_MAX_HYPER 8

/** @brief Famille d'un optimiseur : elle fixe le moteur qui applique le pas. */
typedef enum optim_family {
    OPTIM_ELEMENT = 0, /**< Mise à jour élément par élément. */
    OPTIM_GLOBAL, /**< Le pas a besoin de réductions (normes, moments factorisés). */
    OPTIM_MATRIX /**< Le paramètre est traité comme une matrice. */
} optim_family_t;

/** @brief Optimiseur, généré depuis optim_op_list.def. */
typedef enum optim_kind {
    #define OPTIM_OP(family, name, id, nstate, args) OPTIM_##id,
    #include "optim_op_list.def"
    #undef OPTIM_OP
    OPTIM_COUNT /**< Nombre d'optimiseurs : sert à valider. */
} optim_kind_t;

/**
 * @brief Optimiseur : ses paramètres, ses hyperparamètres et son état.
 * @note Proposition de départ, à ajuster. state contient nparams * nstate tenseurs,
 * rangés paramètre par paramètre, créés au premier pas.
 */
typedef struct optim {
    optim_kind_t kind; /**< Algorithme. */
    autograd_node_t **params; /**< Les paramètres à mettre à jour (feuilles requires_grad). */
    size_t nparams; /**< Nombre de paramètres. */
    tensor_t **state; /**< État de chaque paramètre (moments, tampons), NULL avant le premier pas. */
    double hyper[OPTIM_MAX_HYPER]; /**< Hyperparamètres, dans l'ordre de optim_op_list.def. */
    uint64_t step; /**< Nombre de pas faits, à partir de 0. */
} optim_t;

/**
 * @brief Terme d'une mise à jour élément par élément (famille OPTIM_ELEMENT).
 * @param param Valeur de l'élément, mise à jour en place.
 * @param grad Gradient de l'élément.
 * @param state Valeurs d'état de l'élément (nstate valeurs), mises à jour en place.
 * @param hyper Hyperparamètres de l'optimiseur.
 * @param step Numéro du pas en cours, à partir de 1.
 */
typedef void (*optim_term_fn)(double *param, double grad, double *state, const double *hyper,
                              uint64_t step);

#endif
