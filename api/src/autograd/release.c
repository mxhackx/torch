/**
 * @file
 * @brief Comptage de références des nœuds : retain et release.
 */
#include "main.h"

/**
 * @brief Libère les tenseurs d'un nœud mort et le met en tête d'une liste.
 * @param head Tête de la liste des nœuds morts à terminer.
 * @param node Nœud dont le refcount vient de tomber à 0.
 * @note Le champ grad, libéré, sert de lien vers le nœud suivant de la liste :
 * pas d'allocation, donc aucune erreur possible pendant une libération.
 */
static void bury(autograd_node_t **head, autograd_node_t *node)
{
    tensor_release(node->grad);
    tensor_release(node->value);
    node->value = NULL;
    node->grad = (tensor_t *)*head;
    *head = node;
}

/**
 * @brief Ajoute une référence à un nœud.
 * @param node Nœud, NULL refusé.
 * @return Le même nœud, ou NULL (set_error) si node est NULL.
 */
autograd_node_t *autograd_retain(autograd_node_t *node)
{
    if (!node){
        set_error("autograd_retain: node is NULL");
        return NULL;
    }
    node->refcount++;
    return node;
}

/**
 * @brief Retire une référence ; à 0, libère le nœud et ses parents devenus inutiles.
 * @param node Nœud, NULL ignoré.
 * @note Itérative : une chaîne de milliers de nœuds ne consomme pas la pile.
 * Un parent partagé n'est libéré qu'une fois, quand sa dernière référence part.
 */
void autograd_release(autograd_node_t *node)
{
    autograd_node_t *head = NULL;
    autograd_node_t *dead;
    autograd_node_t *parent;

    if (!node)
        return;
    if (--node->refcount == 0)
        bury(&head, node);
    while (head){
        dead = head;
        head = (autograd_node_t *)dead->grad;
        for (uint8_t i = 0; i < dead->nparents; i++){
            parent = dead->parents[i];
            if (--parent->refcount == 0)
                bury(&head, parent);
        }
        free(dead);
    }
}
