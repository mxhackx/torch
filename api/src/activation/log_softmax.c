/**
 * @file
 * @brief Log-softmax sur la dernière dimension : valeur et produit jacobienne-vecteur.
 */
#include "main.h"
#include <math.h>

/**
 * @brief Log-softmax d'une ligne, sans dépassement.
 * @param row Les n valeurs, finies.
 * @param n Taille de la ligne.
 * @param upstream Inutilisé (NULL).
 * @param out Reçoit v - max - log(somme exp(v - max)).
 */
static void log_softmax_row(const double *row, size_t n, const double *upstream, double *out)
{
    double max;
    double shift = log(activation_sum_exp(row, n, &max));

    (void)upstream;
    for (size_t i = 0; i < n; i++)
        out[i] = row[i] - max - shift;
}

/**
 * @brief Produit jacobienne-vecteur du log-softmax pour une ligne.
 * @param row Les n valeurs, finies.
 * @param n Taille de la ligne.
 * @param upstream Gradient amont, n valeurs.
 * @param out Reçoit upstream - softmax(row) somme(upstream).
 */
static void log_softmax_back_row(const double *row, size_t n, const double *upstream, double *out)
{
    double total = 0.0;

    log_softmax_row(row, n, NULL, out);
    for (size_t i = 0; i < n; i++)
        total += upstream[i];
    for (size_t i = 0; i < n; i++)
        out[i] = upstream[i] - exp(out[i]) * total;
}

/**
 * @brief Log-softmax sur la dernière dimension.
 * @param x Entrée finie : la dernière dimension est celle des classes.
 * @return Un nouveau tenseur de la forme de x (log des probabilités), ou NULL (set_error).
 */
tensor_t *activation_log_softmax(const tensor_t *x)
{
    return activation_rowwise("activation_log_softmax", x, NULL, log_softmax_row);
}

/**
 * @brief Produit jacobienne-vecteur du log-softmax.
 * @param x Entrée du log-softmax, finie.
 * @param upstream Gradient venant de l'aval, de la forme de x.
 * @return Un tenseur de la forme de x, ou NULL (set_error).
 */
tensor_t *activation_log_softmax_grad(const tensor_t *x, const tensor_t *upstream)
{
    if (!upstream){
        set_error("activation_log_softmax_grad: upstream must not be NULL");
        return NULL;
    }
    return activation_rowwise("activation_log_softmax_grad", x, upstream, log_softmax_back_row);
}
