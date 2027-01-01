/**
 * @file
 * @brief Prototypes du module layers : couches, à la manière de torch.nn.
 */
#ifndef LAYERS_PROTO_H
    #define LAYERS_PROTO_H
    #include "struct.h"

/*
 * Principe. Une couche est un objet qui garde ses paramètres (des feuilles autograd)
 * et dont layer_forward compose les opérations autograd existantes : il n'y a aucune
 * rétropropagation à écrire par couche, autograd_backward suffit.
 *   layer_t *fc = layer_linear(784, 128, true);
 *   autograd_node_t *y = layer_forward(fc, x);
 *   optim_t *opt = optim_adam(layer_params(fc, &n), n, ...);
 * Les constructeurs de base sont générés depuis layer_op_list.def, un par couche ; ceux
 * de convolution sont dans le module cnn. Tous rendent un layer_t et se posent dans
 * un nn_t.
 */

/* À IMPLÉMENTER : constructeurs, un par ligne de layer_op_list.def */
    #define LAYER_UNPAREN(...) __VA_ARGS__
    #define LAYER_OP(family, name, id, nparams, nbuffers, args) \
API layer_t *layer_##name(LAYER_UNPAREN args);
    #include "layer_op_list.def"
    #undef LAYER_OP

/* À IMPLÉMENTER : interface commune à toutes les couches (cnn comprise) */
/* Calcule la sortie de la couche et l'ajoute au graphe (x n'est pas consommé) */
API autograd_node_t *layer_forward(layer_t *layer, autograd_node_t *x);
/* Paramètres appris ; n reçoit leur nombre (le tableau appartient à la couche) */
API autograd_node_t *const *layer_params(const layer_t *layer, size_t *n);
/* Passe en mode entraînement (true) ou évaluation (false) */
API void layer_train(layer_t *layer, bool training);
/* Efface le gradient de tous les paramètres */
API void layer_zero_grad(layer_t *layer);
/* Nombre total d'éléments appris */
API uint64_t layer_num_params(const layer_t *layer);
/* Libère la couche et ses paramètres */
API void layer_free(layer_t *layer);

/* Internes, sans API */

/* À IMPLÉMENTER : moteurs du forward, un par famille */
/* Crée une couche : alloue les tableaux et copie nhyper hyperparamètres */
layer_t *layer_new(const char *caller, layer_kind_t kind, size_t nparams, size_t nbuffers,
                   const double *hyper, size_t nhyper);
/* Couches sans paramètre (activations, flatten, dropout) */
autograd_node_t *layer_run_stateless(layer_t *layer, autograd_node_t *x);
/* Couches à poids (linear, embedding) */
autograd_node_t *layer_run_learned(layer_t *layer, autograd_node_t *x);
/* Couches de normalisation */
autograd_node_t *layer_run_norm(layer_t *layer, autograd_node_t *x);
/* Couches récurrentes : x de forme (lot, temps, entrée), sortie (lot, temps, caché) */
autograd_node_t *layer_run_recurrent(layer_t *layer, autograd_node_t *x);
/* Attention multi-têtes : x de forme (lot, temps, embed_dim) */
autograd_node_t *layer_run_attention(layer_t *layer, autograd_node_t *x);
/* Initialisation des poids : uniforme de Kaiming (fan_in) ou de Xavier */
bool layer_init_kaiming(const char *caller, tensor_t *weight, uint64_t fan_in);
bool layer_init_xavier(const char *caller, tensor_t *weight, uint64_t fan_in, uint64_t fan_out);

#endif
