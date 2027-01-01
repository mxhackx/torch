/**
 * @file
 * @brief Prototypes du module nn : réseaux, entraînement et sauvegarde.
 */
#ifndef NN_PROTO_H
    #define NN_PROTO_H
    #include "struct.h"
    #include "../../optim/include/proto.h"

/*
 * Principe. Un nn_t enchaîne des couches (layers et cnn) et pose la boucle
 * d'entraînement par-dessus l'autograd et l'optimiseur :
 *   nn_t *net = nn_mlp((uint64_t[]){784, 128, 10}, 3, LAYER_RELU);
 *   optim_t *opt = optim_adam(net->params, net->nparams, 1e-3, 0.9, 0.999, 1e-8, 0);
 *   nn_fit(net, opt, autograd_loss_cross_entropy, x, y, 10, 32, history);
 *   tensor_t *pred = nn_predict(net, x);
 */

/* À IMPLÉMENTER : construction */
/* Réseau séquentiel : il prend possession des couches (le tableau est copié) */
API nn_t *nn_sequential(layer_t *const *layers, size_t nlayers);
/* Perceptron multicouche : sizes[0] entrées, ..., sizes[n - 1] sorties, une activation
 * (LAYER_RELU, LAYER_SIGMOID, LAYER_TANH...) entre deux couches linéaires */
API nn_t *nn_mlp(const uint64_t *sizes, size_t nsizes, layer_kind_t activation);
/* Libère le réseau et toutes ses couches */
API void nn_free(nn_t *net);

/* À IMPLÉMENTER : utilisation */
/* Forward dans le graphe : la sortie garde le lien avec les paramètres */
API autograd_node_t *nn_forward(nn_t *net, autograd_node_t *x);
/* Prédiction sans gradient, en mode évaluation : rend un tenseur */
API tensor_t *nn_predict(nn_t *net, const tensor_t *x);
/* Passe toutes les couches en mode entraînement ou évaluation */
API void nn_train(nn_t *net, bool training);
/* Efface le gradient de tous les paramètres */
API void nn_zero_grad(nn_t *net);
/* Nombre total d'éléments appris */
API uint64_t nn_num_params(const nn_t *net);

/* À IMPLÉMENTER : entraînement */
/* Fonction de perte au format des autograd_loss_* sans paramètre */
typedef autograd_node_t *(*nn_loss_fn)(autograd_node_t *pred, autograd_node_t *target,
                                       int reduction);
/* Un pas : forward, perte, backward, optim_step, zero_grad. Rend la perte (NaN si erreur) */
API double nn_train_step(nn_t *net, optim_t *opt, nn_loss_fn loss, const tensor_t *x,
                         const tensor_t *y);
/* Entraîne par lots ; history (epochs valeurs, peut être NULL) reçoit la perte moyenne de chaque époque */
API bool nn_fit(nn_t *net, optim_t *opt, nn_loss_fn loss, const tensor_t *x,
                const tensor_t *y, uint64_t epochs, uint64_t batch_size, double *history);
/* Perte moyenne sur un jeu de données, sans gradient */
API double nn_evaluate(nn_t *net, nn_loss_fn loss, const tensor_t *x, const tensor_t *y);

/* À IMPLÉMENTER : sérialisation (Safetensors, prévue) */
/* Écrit les paramètres dans un fichier */
API bool nn_save(const nn_t *net, const char *path);
/* Lit les paramètres d'un fichier : le réseau doit avoir la même architecture */
API bool nn_load(nn_t *net, const char *path);

#endif
