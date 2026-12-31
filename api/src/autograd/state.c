/**
 * @file
 * @brief État du module autograd par thread : compteur d'id et mode sans gradient.
 */
#include "main.h"
static _Thread_local uint64_t autograd_id = 0;
static _Thread_local bool grad_enabled = true;

/**
 * @brief Donne l'identifiant du prochain nœud.
 * @return Un id strictement croissant, le premier vaut 1 (0 est réservé).
 * @note Un compteur par thread.
 */
uint64_t autograd_next_id(void)
{
    return ++autograd_id;
}

/**
 * @brief Active ou désactive l'enregistrement du graphe pour le thread courant.
 * @param enabled true : les opérations gardent leurs parents ; false : elles
 * ne créent que des feuilles sans gradient (inférence).
 * @return L'état précédent, à restaurer à la fin d'une section sans gradient.
 * @note L'état est propre à chaque thread. Il n'agit que sur la création des
 * nœuds, jamais sur autograd_backward.
 */
bool autograd_set_grad_enabled(bool enabled)
{
    bool before = grad_enabled;

    grad_enabled = enabled;
    return before;
}

/**
 * @brief Indique si le thread courant enregistre le graphe.
 * @return true si les opérations gardent leurs parents.
 */
bool autograd_is_grad_enabled(void)
{
    return grad_enabled;
}
