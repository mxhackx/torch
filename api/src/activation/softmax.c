/**
 * @file
 * @brief Softmax sur la dernière dimension : valeur et produit jacobienne-vecteur.
 */
#include "main.h"
#include <math.h>

/**
 * @brief Softmax d'une ligne, sans dépassement.
 * @param row Les n valeurs, finies.
 * @param n Taille de la ligne.
 * @param upstream Inutilisé (NULL).
 * @param out Reçoit exp(v - max) / somme.
 */
static void softmax_row(const double *row, size_t n, const double *upstream, double *out)
{
    double max;
    double sum = activation_sum_exp(row, n, &max);

    (void)upstream;
    for (size_t i = 0; i < n; i++)
        out[i] = exp(row[i] - max) / sum;
}

/**
 * @brief Produit jacobienne-vecteur du softmax pour une ligne.
 * @param row Les n valeurs, finies.
 * @param n Taille de la ligne.
 * @param upstream Gradient amont, n valeurs.
 * @param out Reçoit s (upstream - somme(upstream s)), avec s = softmax(row).
 */
static void softmax_back_row(const double *row, size_t n, const double *upstream, double *out)
{
    double dot = 0.0;

    softmax_row(row, n, NULL, out);
    for (size_t i = 0; i < n; i++)
        dot += upstream[i] * out[i];
    for (size_t i = 0; i < n; i++)
        out[i] *= upstream[i] - dot;
}

/**
 * @brief Softmax sur la dernière dimension.
 * @param x Entrée finie : la dernière dimension est celle des classes.
 * @return Un nouveau tenseur de la forme de x (chaque ligne somme à 1), ou NULL (set_error).
 */
tensor_t *activation_softmax(const tensor_t *x)
{
    return activation_rowwise("activation_softmax", x, NULL, softmax_row);
}

/**
 * @brief Produit jacobienne-vecteur du softmax.
 * @param x Entrée du softmax, finie.
 * @param upstream Gradient venant de l'aval, de la forme de x.
 * @return Un tenseur de la forme de x, ou NULL (set_error).
 * @note La jacobienne n x n n'est pas construite : le coût est linéaire par ligne.
 */
tensor_t *activation_softmax_grad(const tensor_t *x, const tensor_t *upstream)
{
    if (!upstream){
        set_error("activation_softmax_grad: upstream must not be NULL");
        return NULL;
    }
    return activation_rowwise("activation_softmax_grad", x, upstream, softmax_back_row);
}
