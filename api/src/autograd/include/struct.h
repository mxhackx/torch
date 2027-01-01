/**
 * @file
 * @brief Types du module autograd : nœud du graphe de calcul et opérations.
 */
#ifndef AUTOGRAD_STRUCT_H
    #define AUTOGRAD_STRUCT_H
    #include "../../tensor/include/proto.h"

/** @brief Nombre maximal de parents d'un nœud. */
#define AUTOGRAD_MAX_PARENTS 128

/** @brief Nombre maximal d'axes mémorisés dans un nœud (reduce, transpose). */
#define AUTOGRAD_MAX_AXES 4

/** @brief Opération qui a produit un nœud. */
typedef enum autograd_op {
    AG_LEAF = 0, /**< Feuille : donnée ou paramètre, aucun parent. */
    AG_ADD, /**< a + b. */
    AG_SUB, /**< a - b. */
    AG_MUL, /**< a * b. */
    AG_DIV, /**< a / b. */
    AG_MOD, /**< a % b (fmod). */
    AG_POW, /**< a ^ b (une constante est une feuille de rang 0). */
    AG_MAXIMUM, /**< max élément par élément de a et b. */
    AG_MINIMUM, /**< min élément par élément de a et b. */
    AG_NEG, /**< -a. */
    AG_ABS, /**< |a|. */
    AG_LOG, /**< log(a). */
    AG_EXP, /**< exp(a). */
    AG_SQRT, /**< sqrt(a). */
    AG_SQUARE, /**< a * a. */
    AG_SIGN, /**< signe de a (gradient nul). */
    AG_MATMUL, /**< a @ b. */
    AG_DOT, /**< Produit scalaire de deux vecteurs. */
    AG_SUM, /**< Somme sur un axe. */
    AG_MEAN, /**< Moyenne sur un axe. */
    AG_MAX, /**< Maximum sur un axe. */
    AG_MIN, /**< Minimum sur un axe. */
    AG_TRANSPOSE, /**< Échange de deux axes. */
    AG_UNSQUEEZE, /**< Ajout d'un axe de taille 1. */
    AG_SQUEEZE, /**< Retrait des axes de taille 1. */
    AG_EXPAND, /**< Diffusion vers une forme. */
    AG_CONTIGUOUS, /**< Copie contiguë. */
    AG_CAST, /**< Changement de dtype. */
    /* Opérations fusionnées (activations et pertes), générées par fused_op_list.def */
    #define FUSED_OP(kind, name, enu) AG_##enu,
    #include "fused_op_list.def"
    #undef FUSED_OP
    AG_COUNT /**< Nombre d'opérations : sert à valider. */
} autograd_op_t;

/**
 * @brief Nœud du graphe de calcul : une valeur, son gradient et ses parents.
 * @note Les parents sont alloués avec le nœud, en un seul bloc :
 * malloc(sizeof(autograd_node_t) + nparents * sizeof(autograd_node_t *)).
 * Les champs sont rangés du plus gros au plus petit : l'en-tête fait 40
 * octets, sans padding (parents[] doit commencer sur un multiple de 8,
 * l'alignement d'un pointeur : les 4 octets restants servent aux axes).
 */
typedef struct autograd_node {
    tensor_t *value; /**< Résultat de l'opération (possédé par le nœud). */
    tensor_t *grad; /**< Gradient accumulé, NULL tant que backward n'a pas eu lieu. */
    uint64_t id; /**< Numéro de création : backward parcourt les ids décroissants. */
    uint32_t refcount; /**< Nombre de références au nœud. */
    autograd_op_t op; /**< Opération qui a créé le nœud. */
    bool keepdim; /**< Pour sum et mean : garder l'axe réduit (taille 1). */
    bool requires_grad; /**< true : le gradient de ce nœud est demandé. */
    uint8_t nparents; /**< Nombre de parents, 0 à AUTOGRAD_MAX_PARENTS. */
    uint8_t naxes; /**< Nombre d'axes utilisés dans axes, 0 à AUTOGRAD_MAX_AXES. */
    uint8_t axes[AUTOGRAD_MAX_AXES]; /**< Axes de l'opération : réduit (sum...) ou échangés (transpose). */
    struct autograd_node *parents[]; /**< Entrées de l'opération (nparents pointeurs). */
} autograd_node_t;

/** @brief Fonction de tensor à deux entrées (add, mul, matmul, dot...). */
typedef tensor_t *(*autograd_binary_fn_t)(const tensor_t *, const tensor_t *);

/** @brief Fonction de tensor à une entrée (neg, exp, log, squeeze...). */
typedef tensor_t *(*autograd_unary_fn_t)(const tensor_t *);

/** @brief Réduction de tensor sur un axe (sum, mean, max, min). */
typedef tensor_t *(*autograd_reduce_fn_t)(const tensor_t *, int, bool);

/**
 * @brief Règle de rétropropagation d'une opération fusionnée.
 * @param node Nœud dont on rétropropage : node->grad est le gradient amont.
 * @param parent Indice du parent dont on veut la contribution.
 * @param out Reçoit la contribution (à libérer), ou NULL si ce parent n'en a pas
 * (cible d'une perte, paramètre constant, poids).
 * @return true en cas de succès, false sinon (set_error).
 */
typedef bool (*autograd_fused_rule_t)(const struct autograd_node *node, size_t parent,
                                      tensor_t **out);

#endif
