/**
 * @file
 * @brief Opérations de forme du graphe : transpose, unsqueeze, expand, cast.
 */
#include "main.h"

/**
 * @brief Refuse un opérande NULL.
 * @param caller Nom de la fonction publique, pour l'erreur.
 * @param a Opérande.
 * @return true si a n'est pas NULL, false sinon (set_error).
 */
static bool check_operand(const char *caller, const autograd_node_t *a)
{
    if (a)
        return true;
    set_error("%s: operand is NULL", caller);
    return false;
}

/**
 * @brief Mémorise deux axes sur un nœud enregistré.
 * @param node Nœud, NULL accepté.
 * @param naxes Nombre d'axes à mémoriser, 1 ou 2.
 * @param first Premier axe.
 * @param second Second axe, ignoré si naxes vaut 1.
 * @return Le même nœud.
 * @note Une feuille (mode sans gradient) n'en a pas besoin : rien n'est écrit.
 */
static autograd_node_t *with_axes(autograd_node_t *node, uint8_t naxes, uint8_t first, uint8_t second)
{
    if (!node || node->nparents == 0)
        return node;
    node->naxes = naxes;
    node->axes[0] = first;
    node->axes[1] = second;
    return node;
}

/**
 * @brief Échange deux axes.
 * @param a Opérande, NULL refusé.
 * @param dim0 Premier axe.
 * @param dim1 Second axe.
 * @return Le nœud résultat (une vue), ou NULL (set_error).
 */
autograd_node_t *autograd_transpose(autograd_node_t *a, uint8_t dim0, uint8_t dim1)
{
    if (!check_operand("autograd_transpose", a))
        return NULL;
    return with_axes(autograd_record(AG_TRANSPOSE, tensor_transpose(a->value, dim0, dim1), 1, &a),
                     2, dim0, dim1);
}

/**
 * @brief Ajoute un axe de taille 1.
 * @param a Opérande, NULL refusé.
 * @param dim Position du nouvel axe.
 * @return Le nœud résultat (une vue), ou NULL (set_error).
 */
autograd_node_t *autograd_unsqueeze(autograd_node_t *a, uint8_t dim)
{
    if (!check_operand("autograd_unsqueeze", a))
        return NULL;
    return with_axes(autograd_record(AG_UNSQUEEZE, tensor_unsqueeze(a->value, dim), 1, &a),
                     1, dim, 0);
}

/**
 * @brief Diffuse un opérande vers une forme.
 * @param a Opérande, NULL refusé.
 * @param ndim Nombre de dimensions de la forme.
 * @param shape Forme cible.
 * @return Le nœud résultat (une vue), ou NULL (set_error).
 * @note La forme d'origine se relit dans a pour la rétropropagation.
 */
autograd_node_t *autograd_expand(autograd_node_t *a, uint8_t ndim, const uint64_t *shape)
{
    if (!check_operand("autograd_expand", a))
        return NULL;
    return autograd_record(AG_EXPAND, tensor_expand(a->value, ndim, shape), 1, &a);
}

/**
 * @brief Convertit vers un autre dtype.
 * @param a Opérande, NULL refusé.
 * @param dtype Type visé.
 * @return Le nœud résultat (une copie), ou NULL (set_error).
 * @note Le dtype d'origine se relit dans a pour la rétropropagation.
 */
autograd_node_t *autograd_cast(autograd_node_t *a, dtype_t dtype)
{
    if (!check_operand("autograd_cast", a))
        return NULL;
    return autograd_record(AG_CAST, tensor_cast(a->value, dtype), 1, &a);
}
