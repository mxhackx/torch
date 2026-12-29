/**
 * @file
 * @brief Prototypes du module autograd : graphe de calcul et rétropropagation.
 */
#ifndef AUTOGRAD_PROTO_H
    #define AUTOGRAD_PROTO_H
    #include "struct.h"

/*
 * Principe : chaque opération crée un autograd_node_t qui garde ses parents
 * et sa règle backward. autograd_backward(racine) parcourt le graphe en ordre
 * topologique inverse et accumule les gradients dans node->grad.
 * Les nœuds sont comptés en références, comme tensor_t et storage_t.
 * Les pertes de loss/ appellent ces opérations pour être différentiables.
 */

/*
 * ============================ À IMPLÉMENTER ============================
 *
 * Cycle de vie :
 * API autograd_node_t *autograd_leaf(tensor_t *value, bool requires_grad);
 * API autograd_node_t *autograd_retain(autograd_node_t *node);
 * API void autograd_release(autograd_node_t *node);
 *
 * Opérations (une par autograd_op_t) :
 * API autograd_node_t *autograd_add(autograd_node_t *a, autograd_node_t *b);
 * API autograd_node_t *autograd_sub(...);
 * API autograd_node_t *autograd_mul(...);
 * API autograd_node_t *autograd_div(...);
 * API autograd_node_t *autograd_matmul(...);
 *
 * Rétropropagation :
 * API int autograd_backward(autograd_node_t *root);
 * API void autograd_zero_grad(autograd_node_t *node);
 *
 * Questions ouvertes : gradient d'un résultat non scalaire (racine),
 * broadcast dans backward (réduire le gradient à la forme du parent),
 * mode « sans gradient » pour l'inférence.
 */

#endif
