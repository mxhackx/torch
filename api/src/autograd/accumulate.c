/**
 * @file
 * @brief Accumulation des gradients dans les nœuds, et remise à zéro.
 */
#include "main.h"
#include <string.h>

/**
 * @brief Vérifie qu'une contribution a la forme de la valeur du nœud.
 * @param node Nœud qui reçoit la contribution.
 * @param contribution Contribution à ajouter.
 * @return true si les formes sont égales, false sinon (set_error).
 */
static bool same_shape(const autograd_node_t *node, const tensor_t *contribution)
{
    const tensor_t *value = node->value;

    if (tensor_ndim(value) == tensor_ndim(contribution)
        && memcmp(tensor_shape(value), tensor_shape(contribution),
                  tensor_ndim(value) * sizeof(uint64_t)) == 0)
        return true;
    set_error("autograd_accumulate: the gradient must have the shape of the node value");
    return false;
}

/**
 * @brief Ajoute une contribution au gradient d'un nœud.
 * @param node Nœud, NULL refusé.
 * @param contribution Contribution, de la forme de la valeur du nœud, NULL refusé.
 * @return true en cas de succès, false sinon (set_error).
 * @note Le gradient est créé (copie) à la première contribution, puis remplacé
 * par la somme : jamais modifié en place, donc jamais partagé par erreur. Une
 * vue diffusée (stride 0) est d'abord rendue contiguë. Une
 * contribution d'un autre dtype est convertie vers celui du nœud.
 */
bool autograd_accumulate(autograd_node_t *node, const tensor_t *contribution)
{
    tensor_t *converted = NULL;
    tensor_t *flat;
    tensor_t *sum;
    const tensor_t *c = contribution;

    if (!node || !contribution){
        set_error("autograd_accumulate: %s is NULL", node ? "contribution" : "node");
        return false;
    }
    if (!same_shape(node, contribution))
        return false;
    if (tensor_dtype(contribution) != tensor_dtype(node->value)){
        converted = tensor_cast(contribution, tensor_dtype(node->value));
        if (!converted)
            return false;
        c = converted;
    }
    if (!node->grad){
        flat = tensor_contiguous(c);
        node->grad = flat ? tensor_clone(flat) : NULL;
        tensor_release(flat);
        sum = node->grad;
    } else {
        sum = tensor_add(node->grad, c);
        if (sum){
            tensor_release(node->grad);
            node->grad = sum;
        }
    }
    tensor_release(converted);
    return sum != NULL;
}

/**
 * @brief Efface le gradient d'un nœud.
 * @param node Nœud, NULL ignoré.
 */
void autograd_zero_grad(autograd_node_t *node)
{
    if (!node)
        return;
    tensor_release(node->grad);
    node->grad = NULL;
}
