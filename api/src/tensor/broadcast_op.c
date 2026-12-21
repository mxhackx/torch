/**
 * @file
 * @brief Opération binaire élément par élément avec diffusion (broadcast).
 */
#include "main.h"

/**
 * @brief Combine deux tenseurs de shapes compatibles, élément par élément.
 *
 * Les deux opérandes sont d'abord étendus à leur shape commune, par des vues
 * sans copie (stride nul sur les dimensions répétées), puis combinés par
 * tensor_elementwise. Un tenseur à 2 dimensions peut ainsi être combiné avec un
 * tenseur à 4 dimensions, ou un vecteur avec une matrice.
 *
 * @param caller Nom de la fonction appelante, pour le message d'erreur.
 * @param a Premier opérande.
 * @param b Second opérande (les poids, par exemple).
 * @param op Opération à appliquer.
 * @param fns Calculs de l'appelant (obligatoires pour OP_CUSTOM_BINARY, NULL sinon).
 * @return Le résultat, contigu, ou NULL en cas d'échec.
 * @note Les dimensions sont alignées à droite ; elles doivent être égales, ou
 * l'une des deux vaut 1. Pour un poids par ligne, il faut lui donner la shape
 * (n, 1) avec tensor_unsqueeze ou tensor_reshape.
 * @note Le résultat prend le dtype promu et la shape commune.
 */
tensor_t *tensor_broadcast_elementwise(const char *caller, const tensor_t *a,
    const tensor_t *b, tensor_op_t op, const binary_fns_t *fns)
{
    tensor_t *view_a = NULL;
    tensor_t *view_b = NULL;
    tensor_t *out;

    if (!tensor_is_valid(caller, a) || !tensor_is_valid(caller, b))
        return NULL;
    if (!tensor_broadcast(a, b, &view_a, &view_b))
        return NULL;
    out = tensor_elementwise(caller, view_a, view_b, op, fns);
    tensor_release(view_a);
    tensor_release(view_b);
    return out;
}
