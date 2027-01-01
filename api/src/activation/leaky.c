/**
 * @file
 * @brief Activations à pente paramétrable : Leaky ReLU et ELU.
 */
#include "main.h"
#include <math.h>

/**
 * @brief Vérifie le paramètre alpha.
 * @param caller Nom de la fonction publique, pour l'erreur.
 * @param alpha Paramètre à vérifier.
 * @return true s'il est fini, false sinon (set_error).
 */
static bool check_alpha(const char *caller, double alpha)
{
    if (isfinite(alpha))
        return true;
    set_error("%s: alpha must be finite, got %g", caller, alpha);
    return false;
}

/**
 * @brief Terme de activation_leaky_relu : f(x) = x si x >= 0, alpha x sinon.
 * @param x Entrée.
 * @param a Paramètres (alpha).
 * @param value Reçoit f(x).
 * @param grad Reçoit f'(x).
 */
static void leaky_relu_term(double x, const double *a, double *value, double *grad)
{
    *value = x >= 0.0 ? x : a[0] * x;
    *grad = x >= 0.0 ? 1.0 : a[0];
}

/**
 * @brief Terme de activation_elu : f(x) = x si x >= 0, alpha (exp(x) - 1) sinon.
 * @param x Entrée.
 * @param a Paramètres (alpha).
 * @param value Reçoit f(x).
 * @param grad Reçoit f'(x).
 */
static void elu_term(double x, const double *a, double *value, double *grad)
{
    *value = x >= 0.0 ? x : a[0] * expm1(x);
    *grad = x >= 0.0 ? 1.0 : a[0] * exp(x);
}

/**
 * @brief Valeur de leaky_relu, élément par élément.
 * @param x Entrée, de forme quelconque.
 * @param alpha Pente pour x < 0, finie.
 * @return Un nouveau tenseur de la forme de x, ou NULL (set_error).
 */
tensor_t *activation_leaky_relu(const tensor_t *x, double alpha)
{
    const double a[] = {alpha};

    if (!check_alpha("activation_leaky_relu", alpha))
        return NULL;
    return activation_elementwise("activation_leaky_relu", x, leaky_relu_term, a, false);
}

/**
 * @brief Dérivée de leaky_relu, élément par élément.
 * @param x Entrée, de forme quelconque.
 * @param alpha Pente pour x < 0, finie.
 * @return Un nouveau tenseur de la forme de x, ou NULL (set_error).
 */
tensor_t *activation_leaky_relu_grad(const tensor_t *x, double alpha)
{
    const double a[] = {alpha};

    if (!check_alpha("activation_leaky_relu_grad", alpha))
        return NULL;
    return activation_elementwise("activation_leaky_relu_grad", x, leaky_relu_term, a, true);
}

/**
 * @brief Valeur de elu, élément par élément.
 * @param x Entrée, de forme quelconque.
 * @param alpha Amplitude pour x < 0, finie.
 * @return Un nouveau tenseur de la forme de x, ou NULL (set_error).
 */
tensor_t *activation_elu(const tensor_t *x, double alpha)
{
    const double a[] = {alpha};

    if (!check_alpha("activation_elu", alpha))
        return NULL;
    return activation_elementwise("activation_elu", x, elu_term, a, false);
}

/**
 * @brief Dérivée de elu, élément par élément.
 * @param x Entrée, de forme quelconque.
 * @param alpha Amplitude pour x < 0, finie.
 * @return Un nouveau tenseur de la forme de x, ou NULL (set_error).
 */
tensor_t *activation_elu_grad(const tensor_t *x, double alpha)
{
    const double a[] = {alpha};

    if (!check_alpha("activation_elu_grad", alpha))
        return NULL;
    return activation_elementwise("activation_elu_grad", x, elu_term, a, true);
}

