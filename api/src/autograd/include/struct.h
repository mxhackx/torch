/**
 * @file
 * @brief Types du module autograd : nœud du graphe de calcul et opérations.
 */
#ifndef AUTOGRAD_STRUCT_H
    #define AUTOGRAD_STRUCT_H
    #include "../../tensor/include/proto.h"

/** @brief Nombre maximal de parents d'un nœud (opérations unaires ou binaires). */
#define AUTOGRAD_MAX_PARENTS 2

/** @brief Opération qui a produit un nœud. */
typedef enum autograd_op {
    AG_LEAF = 0, /**< Feuille : donnée ou paramètre, aucun parent. */
    AG_ADD, /**< a + b. */
    AG_SUB, /**< a - b. */
    AG_MUL, /**< a * b. */
    AG_DIV, /**< a / b. */
    AG_MATMUL, /**< a @ b. */
    AG_SUM, /**< Somme sur un axe. */
    AG_MEAN, /**< Moyenne sur un axe. */
    AG_POW_SCALAR, /**< a ^ c, c constant. */
    AG_EXP, /**< exp(a). */
    AG_LOG, /**< log(a). */
    AG_COUNT /**< Nombre d'opérations : sert à valider. */
} autograd_op_t;

struct autograd_node;

/**
 * @brief Règle de rétropropagation d'un nœud.
 * @param node Nœud dont le gradient est déjà calculé (node->grad).
 * @return 0 si réussi, -1 sinon (set_error).
 * @note Elle ajoute la contribution de node à chaque parent qui a
 * requires_grad.
 */
typedef int (*autograd_backward_fn)(struct autograd_node *node);

/** @brief Nœud du graphe de calcul : une valeur, son gradient et ses parents. */
typedef struct autograd_node {
    tensor_t *value; /**< Résultat de l'opération (possédé par le nœud). */
    tensor_t *grad; /**< Gradient accumulé, NULL tant que backward n'a pas eu lieu. */
    struct autograd_node *parents[AUTOGRAD_MAX_PARENTS]; /**< Entrées de l'opération. */
    autograd_backward_fn backward; /**< Règle de rétropropagation, NULL pour une feuille. */
    double scalar; /**< Constante de l'opération (exposant, axe...). */
    uint32_t refcount; /**< Nombre de références au nœud. */
    autograd_op_t op; /**< Opération qui a créé le nœud. */
    uint8_t nparents; /**< Nombre de parents utilisés, 0 à AUTOGRAD_MAX_PARENTS. */
    bool requires_grad; /**< true : le gradient de ce nœud est demandé. */
} autograd_node_t;

#endif
