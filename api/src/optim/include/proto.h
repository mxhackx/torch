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
 *   optim_t *opt = optim_adam(params, n, lr, beta1, beta2, eps, weight_decay);
 *   autograd_backward(loss);
 *   optim_step(opt);
 *   optim_zero_grad(opt);
 *   optim_free(opt);
 * Les constructeurs sont générés depuis optim_op_list.def, un par optimiseur :
 * (params, nparams) puis les hyperparamètres de sa ligne, avec leur nom et leur
 * type. Un constructeur range ses hyperparamètres dans opt->hyper, dans cet ordre.
 */

/* À IMPLÉMENTER : constructeurs, un par ligne de optim_op_list.def */
    #define OPTIM_UNPAREN(...) __VA_ARGS__
    #define OPTIM_OP(family, name, id, nstate, args) \
API optim_t *optim_##name(autograd_node_t *const *params, size_t nparams, OPTIM_UNPAREN args);
    #include "optim_op_list.def"
    #undef OPTIM_OP
    #undef OPTIM_UNPAREN

/* À IMPLÉMENTER : pas de descente */
/* Met à jour tous les paramètres à partir de leur gradient */
API bool optim_step(optim_t *opt);
/* Efface le gradient de tous les paramètres */
API void optim_zero_grad(optim_t *opt);
/* Libère l'optimiseur et son état (les paramètres restent à l'appelant) */
API void optim_free(optim_t *opt);

/* Internes, sans API */

/* À IMPLÉMENTER : moteurs, un par famille */
/* Crée un optimiseur : copie les paramètres (retenus) et nhyper hyperparamètres */
optim_t *optim_new(const char *caller, optim_kind_t kind, autograd_node_t *const *params,
                   size_t nparams, const double *hyper, size_t nhyper);
/* Applique un terme à chaque élément de chaque paramètre (famille OPTIM_ELEMENT) */
bool optim_run_element(optim_t *opt, optim_term_fn fn, size_t nstate);

#endif
