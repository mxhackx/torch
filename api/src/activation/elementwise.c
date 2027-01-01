/**
 * @file
 * @brief Moteur des activations élément par élément.
 */
#include "main.h"

/**
 * @brief Applique une activation à chaque élément, ou sa dérivée.
 * @param caller Nom de la fonction publique, pour les erreurs.
 * @param x Entrée, de forme quelconque.
 * @param fn Terme de l'activation.
 * @param params Paramètres de l'activation, NULL s'il n'y en a pas.
 * @param want_grad true pour f'(x), false pour f(x).
 * @return Un nouveau tenseur de la forme de x, ou NULL (set_error).
 */
tensor_t *activation_elementwise(const char *caller, const tensor_t *x, activation_term_fn fn,
                                 const double *params, bool want_grad)
{
    tensor_t *src;
    tensor_t *out = NULL;
    const double *in;
    double *buf;
    double value;
    double grad;
    size_t n;

    if (!activation_check_input(caller, x) || !(src = tensor_cast(x, DT_FLOAT64)))
        return NULL;
    n = tensor_numel(x);
    buf = malloc(n * sizeof(*buf));
    if (!buf)
        set_error("%s: allocation of %zu values failed", caller, n);
    in = tensor_data(src);
    for (size_t i = 0; buf && i < n; i++){
        fn(in[i], params, &value, &grad);
        buf[i] = want_grad ? grad : value;
    }
    if (buf)
        out = activation_make(tensor_dtype(x), tensor_ndim(x), tensor_shape(x), buf);
    free(buf);
    tensor_release(src);
    return out;
}
