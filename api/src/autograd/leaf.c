/**
 * @file
 * @brief Feuilles du graphe : création et accesseurs.
 */
#include "main.h"

/**
 * @brief Crée une feuille à partir d'un tenseur.
 * @param value Tenseur de la feuille, NULL refusé.
 * @param requires_grad true pour un paramètre dont on veut le gradient.
 * @return La feuille (refcount 1), ou NULL (set_error).
 * @note La feuille prend possession de value, même en cas d'échec : l'appelant
 * n'y touche plus. requires_grad exige un dtype flottant ; un entier ou un
 * booléen reste possible pour une donnée.
 */
autograd_node_t *autograd_leaf(tensor_t *value, bool requires_grad)
{
    autograd_node_t *leaf;

    if (!value){
        set_error("autograd_leaf: value is NULL");
        return NULL;
    }
    if (requires_grad && !dtype_is_float(tensor_dtype(value))){
        set_error("autograd_leaf: dtype %s cannot require a gradient, it is not a float type",
                  dtype_name(tensor_dtype(value)));
        tensor_release(value);
        return NULL;
    }
    leaf = autograd_node_new(AG_LEAF, value, 0, NULL);
    if (leaf)
        leaf->requires_grad = requires_grad;
    return leaf;
}

/**
 * @brief Crée une constante : une feuille de rang 0 sans gradient.
 * @param value Valeur de la constante.
 * @param dtype Type de l'élément.
 * @return La feuille (refcount 1), ou NULL (set_error).
 * @note La valeur est convertie vers dtype (tronquée pour un entier).
 */
autograd_node_t *autograd_constant(double value, dtype_t dtype)
{
    tensor_t *tensor = tensor_new(0, NULL, dtype);

    if (!tensor)
        return NULL;
    tensor_store_value(tensor_data(tensor), dtype, (int64_t)value, value);
    return autograd_leaf(tensor, false);
}

/**
 * @brief Donne le tenseur d'un nœud.
 * @param node Nœud, NULL accepté.
 * @return Le tenseur (toujours possédé par le nœud), ou NULL si node est NULL.
 */
tensor_t *autograd_value(const autograd_node_t *node)
{
    return node ? node->value : NULL;
}

/**
 * @brief Donne le gradient d'un nœud.
 * @param node Nœud, NULL accepté.
 * @return Le gradient (possédé par le nœud), NULL avant autograd_backward.
 */
tensor_t *autograd_grad(const autograd_node_t *node)
{
    return node ? node->grad : NULL;
}
