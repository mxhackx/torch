/**
 * @file
 * @brief Prototypes du module optim : optimiseurs et pas de descente.
 */
#ifndef OPTIM_PROTO_H
    #define OPTIM_PROTO_H
    #include "struct.h"

/*
 * Principe. Un optimiseur reçoit ses paramètres, des feuilles autograd qui
 * demandent un gradient. Après autograd_backward, optim_step lit le gradient de
 * chaque paramètre (autograd_grad), met à jour son état et modifie sa valeur en
 * place.
 *   optim_t *opt = optim_adam(params, n, hyper);
 *   autograd_backward(loss);
 *   optim_step(opt);
 *   optim_zero_grad(opt);
 *   optim_free(opt);
 * Les constructeurs sont générés depuis optim_op_list.def, un par optimiseur, avec
 * le même profil : (params, nparams, hyper). hyper suit l'ordre de la ligne de
 * l'optimiseur dans optim_op_list.def.
 */

/* À IMPLÉMENTER : constructeurs, un par ligne de optim_op_list.def */
    #define OPTIM_OP(family, name, id, nstate) \
API optim_t *optim_##name(autograd_node_t *const *params, size_t nparams, const double *hyper);
    #include "optim_op_list.def"
    #undef OPTIM_OP

/* À IMPLÉMENTER : pas de descente */
/* Met à jour tous les paramètres à partir de leur gradient */
API bool optim_step(optim_t *opt);
/* Efface le gradient de tous les paramètres */
API void optim_zero_grad(optim_t *opt);
/* Libère l'optimiseur et son état (les paramètres restent à l'appelant) */
API void optim_free(optim_t *opt);

/* Internes, sans API */

/* À IMPLÉMENTER : moteurs, un par famille */
/* Crée un optimiseur : copie les paramètres (retenus) et les hyperparamètres */
optim_t *optim_new(const char *caller, optim_kind_t kind, autograd_node_t *const *params,
                   size_t nparams, const double *hyper);
/* Applique un terme à chaque élément de chaque paramètre (famille OPTIM_ELEMENT) */
bool optim_run_element(optim_t *opt, optim_term_fn fn, size_t nstate);

#endif
