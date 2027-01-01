/**
 * @file
 * @brief Activation GeLU (erreur gaussienne).
 */
#include "main.h"
#include <math.h>

/**
 * @brief Terme de activation_gelu : f(x) = x Phi(x), Phi la loi normale centrée réduite.
 * @param x Entrée.
 * @param a Paramètres (aucun).
 * @param value Reçoit f(x).
 * @param grad Reçoit f'(x).
 */
static void gelu_term(double x, const double *a, double *value, double *grad)
{
    (void)a;

    double phi = 0.5 * (1.0 + erf(x / sqrt(2.0)));

    *value = x * phi;
    *grad = phi + x * exp(-0.5 * x * x) * 0.3989422804014327;
}

/**
 * @brief Valeur de gelu, élément par élément.
 * @param x Entrée, de forme quelconque.
 * @return Un nouveau tenseur de la forme de x, ou NULL (set_error).
 */
tensor_t *activation_gelu(const tensor_t *x)
{
    return activation_elementwise("activation_gelu", x, gelu_term, NULL, false);
}

/**
 * @brief Dérivée de gelu, élément par élément.
 * @param x Entrée, de forme quelconque.
 * @return Un nouveau tenseur de la forme de x, ou NULL (set_error).
 */
tensor_t *activation_gelu_grad(const tensor_t *x)
{
    return activation_elementwise("activation_gelu_grad", x, gelu_term, NULL, true);
}

