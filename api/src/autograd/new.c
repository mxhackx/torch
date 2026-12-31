/**
 * @file
 * @brief Création d'un nœud du graphe de calcul.
 */
#include "main.h"

/**
 * @brief Vérifie les arguments de autograd_node_new.
 * @param op Opération demandée.
 * @param nparents Nombre de parents demandé.
 * @param parents Tableau des parents.
 * @return true si tout est valide, false sinon (set_error).
 */
static bool check_args(autograd_op_t op, uint8_t nparents, autograd_node_t *const *parents)
{
    if (!autograd_op_is_valid("autograd_node_new", op))
        return false;
    if (nparents > AUTOGRAD_MAX_PARENTS){
        set_error("autograd_node_new: %u parents requested, the maximum is %d",
                  (unsigned)nparents, AUTOGRAD_MAX_PARENTS);
        return false;
    }
    if (nparents > 0 && !parents){
        set_error("autograd_node_new: parents is NULL but nparents is %u", (unsigned)nparents);
        return false;
    }
    for (uint8_t i = 0; i < nparents; i++){
        if (!parents[i]){
            set_error("autograd_node_new: parent %u is NULL", (unsigned)i);
            return false;
        }
    }
    return true;
}

/**
 * @brief Crée un nœud de graphe et retient ses parents.
 * @param op Opération qui produit le nœud (AG_LEAF pour une feuille).
 * @param value Résultat de l'opération.
 * @param nparents Nombre de parents, 0 à AUTOGRAD_MAX_PARENTS.
 * @param parents Les nparents parents (non NULL), ignoré si nparents vaut 0.
 * @return Le nœud (refcount 1, grad NULL), ou NULL (set_error).
 * @note Le nœud prend possession de value : en cas d'échec, value est libérée
 * ici. Chaque parent est retenu (refcount + 1) ; requires_grad vaut le OU de
 * ceux des parents. L'id vient de autograd_next_id.
 */
autograd_node_t *autograd_node_new(autograd_op_t op, tensor_t *value, uint8_t nparents, autograd_node_t *const *parents)
{
    autograd_node_t *node;

    if (!check_args(op, nparents, parents)){
        tensor_release(value);
        return NULL;
    }
    node = calloc(1, sizeof(*node) + nparents * sizeof(node->parents[0]));
    if (!node){
        set_error("autograd_node_new: allocation failed");
        tensor_release(value);
        return NULL;
    }
    node->value = value;
    node->op = op;
    node->refcount = 1;
    node->nparents = nparents;
    node->id = autograd_next_id();
    for (uint8_t i = 0; i < nparents; i++){
        node->parents[i] = parents[i];
        parents[i]->refcount++;
        node->requires_grad = node->requires_grad || parents[i]->requires_grad;
    }
    return node;
}
