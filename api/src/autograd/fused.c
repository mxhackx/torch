/**
 * @file
 * @brief Enregistrement des opérations fusionnées : nœuds, constantes et réduction.
 */
#include "main.h"

/** @brief Nombre maximal de parents d'une opération fusionnée (nœuds et constantes). */
#define FUSED_MAX_PARENTS 4

/**
 * @brief Vérifie que des opérandes ne sont pas NULL.
 * @param caller Nom de la fonction publique, pour l'erreur.
 * @param n Nombre d'opérandes.
 * @param nodes Les opérandes.
 * @return true si aucun n'est NULL, false sinon (set_error).
 */
bool autograd_check_operands(const char *caller, uint8_t n, autograd_node_t *const *nodes)
{
    for (uint8_t i = 0; i < n; i++){
        if (!nodes[i]){
            set_error("%s: operand %u is NULL", caller, (unsigned)i);
            return false;
        }
    }
    return true;
}

/**
 * @brief Crée les constantes de rang 0 qui portent les paramètres réels.
 * @param n Nombre de paramètres.
 * @param params Les valeurs.
 * @param out Reçoit les n constantes (refcount 1).
 * @return true en cas de succès, false sinon : rien n'est alors laissé dans out.
 */
static bool make_constants(uint8_t n, const double *params, autograd_node_t **out)
{
    for (uint8_t i = 0; i < n; i++){
        out[i] = autograd_constant(params[i], DT_FLOAT64);
        if (out[i])
            continue;
        while (i > 0)
            autograd_release(out[--i]);
        return false;
    }
    return true;
}

/**
 * @brief Enregistre le résultat d'une opération fusionnée dans le graphe.
 * @param op Opération fusionnée.
 * @param value Résultat, NULL si le calcul a échoué (l'erreur est déjà posée).
 * @param nnodes Nombre de nœuds parents.
 * @param nodes Les nœuds parents (déjà vérifiés).
 * @param nparams Nombre de paramètres réels.
 * @param params Les paramètres réels, devenus parents après les nœuds.
 * @param reduction Mode de réduction à mémoriser dans axes[0], négatif pour aucun.
 * @return Le nœud, ou NULL (set_error).
 * @note Prend possession de value, même en cas d'échec. Les constantes sont
 * retenues par le nœud : la référence créée ici est rendue avant le retour.
 */
autograd_node_t *autograd_fused(autograd_op_t op, tensor_t *value, uint8_t nnodes,
                                autograd_node_t *const *nodes, uint8_t nparams,
                                const double *params, int reduction)
{
    autograd_node_t *parents[FUSED_MAX_PARENTS] = {NULL};
    autograd_node_t *node;

    if (!value)
        return NULL;
    if (nnodes + nparams > FUSED_MAX_PARENTS){
        set_error("autograd_fused: %u parents, at most %d", (unsigned)(nnodes + nparams), FUSED_MAX_PARENTS);
        tensor_release(value);
        return NULL;
    }
    for (uint8_t i = 0; i < nnodes; i++)
        parents[i] = nodes[i];
    if (!make_constants(nparams, params, parents + nnodes)){
        tensor_release(value);
        return NULL;
    }
    node = autograd_record(op, value, (uint8_t)(nnodes + nparams), parents);
    for (uint8_t i = 0; i < nparams; i++)
        autograd_release(parents[nnodes + i]);
    if (node && node->nparents > 0 && reduction >= 0){
        node->naxes = 1;
        node->axes[0] = (uint8_t)reduction;
    }
    return node;
}
