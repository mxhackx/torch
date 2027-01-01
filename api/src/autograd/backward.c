/**
 * @file
 * @brief Rétropropagation : autograd_backward.
 */
#include "main.h"

/**
 * @brief Vérifie qu'une racine peut être dérivée.
 * @param root Racine.
 * @return true si c'est un nœud à un seul élément qui demande un gradient, false sinon (set_error).
 */
static bool check_root(const autograd_node_t *root)
{
    if (!root){
        set_error("autograd_backward: root is NULL");
        return false;
    }
    if (!root->requires_grad){
        set_error("autograd_backward: root does not require a gradient");
        return false;
    }
    if (tensor_numel(root->value) != 1){
        set_error("autograd_backward: root must be a scalar, it has %zu elements",
                  tensor_numel(root->value));
        return false;
    }
    return true;
}

/**
 * @brief Efface le gradient des nœuds intermédiaires, pour qu'une seconde passe reparte de zéro.
 * @param nodes Nœuds du graphe.
 * @param count Leur nombre.
 * @note Le gradient d'une feuille s'accumule d'une passe à l'autre, pas celui d'un
 * résultat intermédiaire.
 */
static void clear_intermediate(autograd_node_t **nodes, size_t count)
{
    for (size_t i = 0; i < count; i++){
        if (nodes[i]->op != AG_LEAF)
            autograd_zero_grad(nodes[i]);
    }
}

/**
 * @brief Donne à la racine un gradient de 1.
 * @param root Racine.
 * @return true en cas de succès, false sinon (set_error).
 */
static bool seed(autograd_node_t *root)
{
    tensor_t *one = tensor_ones(tensor_ndim(root->value), tensor_shape(root->value),
                                tensor_dtype(root->value));
    bool ok = one && autograd_accumulate(root, one);

    tensor_release(one);
    return ok;
}

/**
 * @brief Rétropropage de la racine vers les feuilles, par id décroissant.
 * @param nodes Nœuds du graphe, triés par id décroissant.
 * @param count Leur nombre.
 * @return true en cas de succès, false sinon (set_error).
 */
static bool propagate(autograd_node_t **nodes, size_t count)
{
    for (size_t i = 0; i < count; i++){
        if (nodes[i]->grad && !autograd_apply_rule(nodes[i]))
            return false;
    }
    return true;
}

/**
 * @brief Calcule le gradient de la racine par rapport à toutes les feuilles qui le demandent.
 * @param root Racine : un nœud à un seul élément (une perte) qui demande un gradient.
 * @return true en cas de succès, false sinon (set_error).
 * @note Le gradient des feuilles s'accumule d'un appel à l'autre : autograd_zero_grad
 * le remet à zéro. Les gradients des nœuds intermédiaires sont conservés jusqu'à la
 * passe suivante.
 */
bool autograd_backward(autograd_node_t *root)
{
    autograd_node_t **nodes;
    size_t count = 0;
    bool ok;

    if (!check_root(root))
        return false;
    nodes = autograd_collect(root, &count);
    if (!nodes)
        return false;
    clear_intermediate(nodes, count);
    ok = seed(root) && propagate(nodes, count);
    free(nodes);
    return ok;
}
