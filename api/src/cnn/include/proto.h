/**
 * @file
 * @brief Prototypes du module cnn : convolutions, pooling et opérations associées.
 */
#ifndef CNN_PROTO_H
    #define CNN_PROTO_H
    #include "struct.h"

/*
 * Principe. Les couches de convolution sont des layer_t (voir le module layers) :
 *   nn_t *net = nn_sequential((layer_t *[]){cnn_conv2d(1, 8, 3, 3, 1, 1, true),
 *                                           layer_relu(), cnn_maxpool2d(2, 2, 0)}, 3);
 * Leur forward appelle les opérations fonctionnelles ci-dessous, qui ajoutent un
 * nœud au graphe autograd. Chaque opération a besoin de sa règle de rétropropagation
 * (im2col + matmul pour la convolution, masque des maxima pour le max-pool) : elles
 * sont donc des opérations du module autograd, dont la règle reste à écrire.
 */

/* À IMPLÉMENTER : constructeurs, un par ligne de cnn_op_list.def */
    #define CNN_UNPAREN(...) __VA_ARGS__
    #define CNN_OP(family, name, id, nparams, nbuffers, args) \
API layer_t *cnn_##name(CNN_UNPAREN args);
    #include "cnn_op_list.def"
    #undef CNN_OP
    #undef CNN_UNPAREN

/* À IMPLÉMENTER : opérations fonctionnelles sur le graphe (x : lot, canaux, hauteur, largeur) */
/* Convolution 2D : weight (sortie, entrée, hauteur, largeur), bias peut être NULL */
API autograd_node_t *cnn_f_conv2d(autograd_node_t *x, autograd_node_t *weight,
                                  autograd_node_t *bias, const cnn_geometry_t *geometry);
/* Convolution 1D : x (lot, canaux, longueur) */
API autograd_node_t *cnn_f_conv1d(autograd_node_t *x, autograd_node_t *weight,
                                  autograd_node_t *bias, uint64_t stride, uint64_t padding);
/* Convolution transposée 2D */
API autograd_node_t *cnn_f_conv_transpose2d(autograd_node_t *x, autograd_node_t *weight,
                                            autograd_node_t *bias,
                                            const cnn_geometry_t *geometry);
/* Max-pool 2D (le gradient va à l'indice du maximum de chaque fenêtre) */
API autograd_node_t *cnn_f_max_pool2d(autograd_node_t *x, const cnn_geometry_t *geometry);
/* Pooling moyen 2D */
API autograd_node_t *cnn_f_avg_pool2d(autograd_node_t *x, const cnn_geometry_t *geometry);
/* Pooling moyen adaptatif : la sortie a la taille (out_h, out_w) */
API autograd_node_t *cnn_f_adaptive_avg_pool2d(autograd_node_t *x, uint64_t out_h,
                                               uint64_t out_w);
/* Agrandit par un facteur entier, au plus proche voisin */
API autograd_node_t *cnn_f_upsample2d(autograd_node_t *x, uint64_t scale_factor);

/* À IMPLÉMENTER : briques sur les tenseurs, utilisées par les opérations et leurs règles */
/* Taille de sortie : (in + 2 pad - kernel) / stride + 1 ; 0 si la fenêtre ne tient pas */
API uint64_t cnn_out_size(uint64_t in, uint64_t kernel, uint64_t stride, uint64_t padding);
/* Déplie les fenêtres : (lot, C, H, W) -> (lot * Hout * Wout, C * kh * kw) */
API tensor_t *cnn_im2col(const tensor_t *x, const cnn_geometry_t *geometry);
/* Opération inverse : replie en additionnant les fenêtres qui se recouvrent */
API tensor_t *cnn_col2im(const tensor_t *cols, uint64_t batch, uint64_t channels,
                         uint64_t height, uint64_t width, const cnn_geometry_t *geometry);

#endif
