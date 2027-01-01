/**
 * @file
 * @brief Règles de rétropropagation de square, sign, dot et matmul.
 */
#include "main.h"

/** @brief Valeur du parent `i` du nœud. */
#define PARENT(node, i) ((node)->parents[i]->value)

/**
 * @brief Règle de square : 2 a g.
 * @param node Nœud a * a.
 * @param out Reçoit la contribution.
 * @return true en cas de succès, false sinon (set_error).
 */
static bool square_rule(const autograd_node_t *node, tensor_t **out)
{
    return autograd_rule_finish(PARENT(node, 0),
                                ag_consume_mul(ag_scaled(PARENT(node, 0), 2.0), node->grad), out);
}

/**
 * @brief Règle de dot : g fois l'autre vecteur.
 * @param node Nœud a . b (un scalaire).
 * @param parent Parent (0 ou 1).
 * @param out Reçoit la contribution, de la forme du parent.
 * @return true en cas de succès, false sinon (set_error).
 */
static bool dot_rule(const autograd_node_t *node, size_t parent, tensor_t **out)
{
    return autograd_rule_finish(PARENT(node, parent),
                                tensor_mul_broadcast(node->grad, PARENT(node, 1 - parent)), out);
}

/**
 * @brief Remet un opérande de matmul en matrice : un vecteur devient une ligne ou une colonne.
 * @param t Opérande de rang 1 ou 2.
 * @param column true pour un vecteur colonne (second opérande), false pour une ligne.
 * @return Un nouveau tenseur de rang 2, ou NULL (set_error).
 */
static tensor_t *as_matrix(const tensor_t *t, bool column)
{
    return tensor_ndim(t) == 2 ? tensor_contiguous(t) : tensor_unsqueeze(t, column ? 1 : 0);
}

/**
 * @brief Transposée contiguë d'une matrice, libérant l'originale.
 * @param own Matrice prise en main.
 * @return La transposée contiguë, ou NULL (set_error).
 */
static tensor_t *transposed(tensor_t *own)
{
    tensor_t *view = own ? tensor_transpose(own, 0, 1) : NULL;
    tensor_t *copy = view ? tensor_contiguous(view) : NULL;

    tensor_release(view);
    tensor_release(own);
    return copy;
}

/**
 * @brief Règle de matmul : g b^T pour a, a^T g pour b.
 * @param node Nœud a @ b, de rang 1 ou 2.
 * @param parent Parent (0 ou 1).
 * @param out Reçoit la contribution, de la forme du parent.
 * @return true en cas de succès, false sinon (set_error).
 * @note Un vecteur est traité comme une ligne (a) ou une colonne (b), et le
 * gradient amont prend la forme (lignes, colonnes) du produit de matrices.
 */
static bool matmul_rule(const autograd_node_t *node, size_t parent, tensor_t **out)
{
    tensor_t *a = as_matrix(PARENT(node, 0), false);
    tensor_t *b = as_matrix(PARENT(node, 1), true);
    tensor_t *g = NULL;
    tensor_t *other;
    tensor_t *t = NULL;
    int64_t shape[2];

    if (a && b){
        shape[0] = (int64_t)tensor_shape(a)[0];
        shape[1] = (int64_t)tensor_shape(b)[1];
        g = tensor_reshape(node->grad, 2, shape);
    }
    if (g){
        other = transposed(tensor_contiguous(parent == 0 ? b : a));
        if (other)
            t = parent == 0 ? tensor_matmul(g, other) : tensor_matmul(other, g);
        tensor_release(other);
    }
    tensor_release(a);
    tensor_release(b);
    tensor_release(g);
    if (!t)
        return false;
    *out = autograd_reshape_like(t, PARENT(node, parent));
    tensor_release(t);
    return *out != NULL;
}

/**
 * @brief Règle de rétropropagation de square, sign, dot et matmul.
 * @param node Nœud de l'une de ces opérations.
 * @param parent Parent dont on veut la contribution.
 * @param out Reçoit la contribution, de la forme du parent.
 * @return true en cas de succès, false sinon (set_error).
 * @note sign a un gradient nul : out vaut NULL et rien n'est ajouté au parent.
 */
bool autograd_rule_product(const autograd_node_t *node, size_t parent, tensor_t **out)
{
    *out = NULL;
    switch (node->op){
    case AG_SQUARE: return square_rule(node, out);
    case AG_SIGN: return true;
    case AG_DOT: return dot_rule(node, parent, out);
    default: return matmul_rule(node, parent, out);
    }
}
