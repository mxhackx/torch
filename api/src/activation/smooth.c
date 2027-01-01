/**
 * @file
 * @brief Activations lisses en S : sigmoïde et tangente hyperbolique.
 */
#include "main.h"
#include <math.h>

/**
 * @brief Terme de activation_sigmoid : f(x) = 1 / (1 + exp(-x)), calculée sans dépassement.
 * @param x Entrée.
 * @param a Paramètres (aucun).
 * @param value Reçoit f(x).
 * @param grad Reçoit f'(x).
 */
static void sigmoid_term(double x, const double *a, double *value, double *grad)
{
    (void)a;

    double s = x >= 0.0 ? 1.0 / (1.0 + exp(-x)) : exp(x) / (1.0 + exp(x));

    *value = s;
    *grad = s * (1.0 - s);
}

/**
 * @brief Terme de activation_tanh : f(x) = tanh(x).
 * @param x Entrée.
 * @param a Paramètres (aucun).
 * @param value Reçoit f(x).
 * @param grad Reçoit f'(x).
 */
static void tanh_term(double x, const double *a, double *value, double *grad)
{
    (void)a;

    double t = tanh(x);

    *value = t;
    *grad = 1.0 - t * t;
}

/**
 * @brief Valeur de sigmoid, élément par élément.
 * @param x Entrée, de forme quelconque.
 * @return Un nouveau tenseur de la forme de x, ou NULL (set_error).
 */
tensor_t *activation_sigmoid(const tensor_t *x)
{
    return activation_elementwise("activation_sigmoid", x, sigmoid_term, NULL, false);
}

/**
 * @brief Dérivée de sigmoid, élément par élément.
 * @param x Entrée, de forme quelconque.
 * @return Un nouveau tenseur de la forme de x, ou NULL (set_error).
 */
tensor_t *activation_sigmoid_grad(const tensor_t *x)
{
    return activation_elementwise("activation_sigmoid_grad", x, sigmoid_term, NULL, true);
}

/**
 * @brief Valeur de tanh, élément par élément.
 * @param x Entrée, de forme quelconque.
 * @return Un nouveau tenseur de la forme de x, ou NULL (set_error).
 */
tensor_t *activation_tanh(const tensor_t *x)
{
    return activation_elementwise("activation_tanh", x, tanh_term, NULL, false);
}

/**
 * @brief Dérivée de tanh, élément par élément.
 * @param x Entrée, de forme quelconque.
 * @return Un nouveau tenseur de la forme de x, ou NULL (set_error).
 */
tensor_t *activation_tanh_grad(const tensor_t *x)
{
    return activation_elementwise("activation_tanh_grad", x, tanh_term, NULL, true);
}

