/**
 * @file
 * @brief Enregistrement des opérations dans le graphe : record, binaire, unaire, réduction.
 */
#include "main.h"

/**
 * @brief Indique si au moins un parent demande un gradient.
 * @param nparents Nombre de parents.
 * @param parents Tableau des parents, NULL accepté (aucun gradient).
 * @return true si un parent a requires_grad.
 */
static bool any_requires_grad(uint8_t nparents, autograd_node_t *const *parents)
{
    if (!parents)
        return false;
    for (uint8_t i = 0; i < nparents; i++){
        if (parents[i] && parents[i]->requires_grad)
            return true;
    }
    return false;
}

/**
 * @brief Ramène un axe (négatif depuis la fin) dans [0, ndim[.
 * @param caller Nom de la fonction, pour l'erreur.
 * @param ndim Nombre de dimensions du tenseur.
 * @param axis Axe demandé.
 * @param out Reçoit l'axe positif.
 * @return true si l'axe est valide, false sinon (set_error).
 */
static bool normalize_axis(const char *caller, uint8_t ndim, int axis, int *out)
{
    if (axis < -(int)ndim || axis >= (int)ndim){
        set_error("%s: axis %d out of range for %u dims", caller, axis, (unsigned)ndim);
        return false;
    }
    *out = axis < 0 ? axis + (int)ndim : axis;
    return true;
}

/**
 * @brief Range le résultat d'une opération dans le graphe.
 * @param op Opération qui a produit value.
 * @param value Résultat, NULL si le calcul a échoué (l'erreur est déjà posée).
 * @param nparents Nombre de parents.
 * @param parents Les parents (non NULL, sauf si nparents vaut 0).
 * @return Le nœud, ou NULL (set_error).
 * @note Le nœud prend possession de value. Si le mode gradient est coupé ou si
 * aucun parent ne demande de gradient, le résultat est une feuille sans parents :
 * rien n'est retenu du graphe.
 */
autograd_node_t *autograd_record(autograd_op_t op, tensor_t *value, uint8_t nparents,
                                 autograd_node_t *const *parents)
{
    if (!value)
        return NULL;
    if (!autograd_is_grad_enabled() || !any_requires_grad(nparents, parents))
        return autograd_node_new(AG_LEAF, value, 0, NULL);
    return autograd_node_new(op, value, nparents, parents);
}

/**
 * @brief Opération à deux entrées : calcule fn(a, b) puis l'enregistre.
 * @param caller Nom de la fonction publique, pour les erreurs.
 * @param op Opération du nœud créé.
 * @param fn Fonction de tensor qui calcule la valeur.
 * @param a Premier opérande.
 * @param b Second opérande.
 * @return Le nœud, ou NULL (set_error).
 */
autograd_node_t *autograd_binary_op(const char *caller, autograd_op_t op, autograd_binary_fn_t fn,
                                    autograd_node_t *a, autograd_node_t *b)
{
    autograd_node_t *parents[2] = {a, b};

    if (!a || !b){
        set_error("%s: %s operand is NULL", caller, a ? "second" : "first");
        return NULL;
    }
    return autograd_record(op, fn(a->value, b->value), 2, parents);
}

/**
 * @brief Opération à une entrée : calcule fn(a) puis l'enregistre.
 * @param caller Nom de la fonction publique, pour les erreurs.
 * @param op Opération du nœud créé.
 * @param fn Fonction de tensor qui calcule la valeur.
 * @param a Opérande.
 * @return Le nœud, ou NULL (set_error).
 */
autograd_node_t *autograd_unary_op(const char *caller, autograd_op_t op, autograd_unary_fn_t fn,
                                   autograd_node_t *a)
{
    if (!a){
        set_error("%s: operand is NULL", caller);
        return NULL;
    }
    return autograd_record(op, fn(a->value), 1, &a);
}

/**
 * @brief Réduction sur un axe : calcule fn(a, axis, keepdim) puis l'enregistre.
 * @param caller Nom de la fonction publique, pour les erreurs.
 * @param op Opération du nœud créé.
 * @param fn Réduction de tensor (sum, mean, max, min).
 * @param a Opérande.
 * @param axis Axe réduit, négatif depuis la fin.
 * @param keepdim true pour garder l'axe avec une taille de 1.
 * @return Le nœud, ou NULL (set_error).
 * @note L'axe est normalisé puis mémorisé dans axes[0], avec keepdim, sur les
 * nœuds enregistrés : la rétropropagation en a besoin.
 */
autograd_node_t *autograd_reduce_op(const char *caller, autograd_op_t op, autograd_reduce_fn_t fn,
                                    autograd_node_t *a, int axis, bool keepdim)
{
    autograd_node_t *node;

    if (!a){
        set_error("%s: operand is NULL", caller);
        return NULL;
    }
    if (!normalize_axis(caller, tensor_ndim(a->value), axis, &axis))
        return NULL;
    node = autograd_record(op, fn(a->value, axis, keepdim), 1, &a);
    if (node && node->nparents > 0){
        node->naxes = 1;
        node->axes[0] = (uint8_t)axis;
        node->keepdim = keepdim;
    }
    return node;
}
