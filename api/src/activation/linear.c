/**
 * @file
 * @brief Activations linéaires par morceaux : identité et ReLU.
 */
#include "main.h"

/**
 * @brief Terme de activation_identity : f(x) = x.
 * @param x Entrée.
 * @param a Paramètres (aucun).
 * @param value Reçoit f(x).
 * @param grad Reçoit f'(x).
 */
static void identity_term(double x, const double *a, double *value, double *grad)
{
    (void)a;

    *value = x;
    *grad = 1.0;
}

/**
 * @brief Terme de activation_relu : f(x) = max(0, x). La dérivée en 0 vaut 0.
 * @param x Entrée.
 * @param a Paramètres (aucun).
 * @param value Reçoit f(x).
 * @param grad Reçoit f'(x).
 */
static void relu_term(double x, const double *a, double *value, double *grad)
{
    (void)a;

    *value = x > 0.0 ? x : 0.0;
    *grad = x > 0.0 ? 1.0 : 0.0;
}

/**
 * @brief Valeur de identity, élément par élément.
 * @param x Entrée, de forme quelconque.
 * @return Un nouveau tenseur de la forme de x, ou NULL (set_error).
 */
tensor_t *activation_identity(const tensor_t *x)
{
    return activation_elementwise("activation_identity", x, identity_term, NULL, false);
}

/**
 * @brief Dérivée de identity, élément par élément.
 * @param x Entrée, de forme quelconque.
 * @return Un nouveau tenseur de la forme de x, ou NULL (set_error).
 */
tensor_t *activation_identity_grad(const tensor_t *x)
{
    return activation_elementwise("activation_identity_grad", x, identity_term, NULL, true);
}

/**
 * @brief Valeur de relu, élément par élément.
 * @param x Entrée, de forme quelconque.
 * @return Un nouveau tenseur de la forme de x, ou NULL (set_error).
 */
tensor_t *activation_relu(const tensor_t *x)
{
    return activation_elementwise("activation_relu", x, relu_term, NULL, false);
}

/**
 * @brief Dérivée de relu, élément par élément.
 * @param x Entrée, de forme quelconque.
 * @return Un nouveau tenseur de la forme de x, ou NULL (set_error).
 */
tensor_t *activation_relu_grad(const tensor_t *x)
{
    return activation_elementwise("activation_relu_grad", x, relu_term, NULL, true);
}

