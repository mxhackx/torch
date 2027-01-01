/**
 * @file
 * @brief Types du module nn : réseau séquentiel.
 */
#ifndef NN_STRUCT_H
    #define NN_STRUCT_H
    #include "../../layers/include/proto.h"

/**
 * @brief Réseau : une suite de couches appliquées dans l'ordre.
 * @note Proposition de départ, à ajuster. Le réseau possède ses couches : nn_free les
 * libère. params regroupe les paramètres de toutes les couches, dans l'ordre, pour les
 * donner à un optimiseur.
 */
typedef struct nn {
    layer_t **layers; /**< Les couches, dans l'ordre du forward. */
    size_t nlayers; /**< Nombre de couches. */
    autograd_node_t **params; /**< Tous les paramètres des couches (tableau plat). */
    size_t nparams; /**< Nombre de paramètres. */
    bool training; /**< Mode du réseau (propagé aux couches). */
} nn_t;

#endif
