/**
 * @file
 * @brief Outils communs aux règles de rétropropagation : forme, constante, diffusion inverse.
 */
#include "main.h"

/**
 * @brief Crée un tenseur de rang 0 du dtype d'un autre, valant value.
 * @param like Tenseur dont on prend le dtype.
 * @param value Valeur de la constante.
 * @return Un nouveau tenseur, ou NULL (set_error).
 */
tensor_t *autograd_scalar_like(const tensor_t *like, double value)
{
    tensor_t *scalar = tensor_new(0, NULL, tensor_dtype(like));

    if (!scalar)
        return NULL;
    tensor_store_value(tensor_data(scalar), tensor_dtype(like), (int64_t)value, value);
    return scalar;
}

/**
 * @brief Donne à un gradient la forme d'un tenseur de même nombre d'éléments.
 * @param grad Gradient à remettre en forme.
 * @param like Tenseur dont on prend la forme.
 * @return Un nouveau tenseur (souvent une vue), ou NULL (set_error).
 */
tensor_t *autograd_reshape_like(const tensor_t *grad, const tensor_t *like)
{
    int64_t shape[UINT8_MAX];

    for (uint8_t i = 0; i < tensor_ndim(like); i++)
        shape[i] = (int64_t)tensor_shape(like)[i];
    return tensor_reshape(grad, tensor_ndim(like), shape);
}

/**
 * @brief Somme un gradient sur les axes diffusés pour retrouver la forme d'un parent.
 * @param grad Gradient de la forme diffusée.
 * @param ndim Nombre de dimensions du parent.
 * @param shape Forme du parent.
 * @return Un nouveau tenseur de la forme du parent, ou NULL (set_error).
 * @note Les axes en tête en trop sont sommés, puis chaque axe où le parent vaut 1
 * et le gradient plus est sommé en gardant l'axe.
 */
tensor_t *autograd_unbroadcast(const tensor_t *grad, uint8_t ndim, const uint64_t *shape)
{
    tensor_t *owned = NULL;
    tensor_t *next;
    const tensor_t *cur = grad;

    for (uint8_t extra = tensor_ndim(grad); extra > ndim; extra--){
        next = tensor_sum(cur, 0, false);
        tensor_release(owned);
        owned = next;
        if (!owned)
            return NULL;
        cur = owned;
    }
    for (uint8_t axis = 0; axis < ndim; axis++){
        if (shape[axis] != 1 || tensor_shape(cur)[axis] == 1)
            continue;
        next = tensor_sum(cur, axis, true);
        tensor_release(owned);
        owned = next;
        if (!owned)
            return NULL;
        cur = owned;
    }
    return owned ? owned : tensor_contiguous(grad);
}

/**
 * @brief Termine une règle : ramène un résultat à la forme du parent.
 * @param like Valeur du parent.
 * @param t Contribution calculée, prise en main (libérée ici), NULL si son calcul a échoué.
 * @param out Reçoit la contribution à la forme du parent.
 * @return true en cas de succès, false sinon (set_error déjà posé par le calcul).
 */
bool autograd_rule_finish(const tensor_t *like, tensor_t *t, tensor_t **out)
{
    *out = NULL;
    if (!t)
        return false;
    *out = autograd_unbroadcast(t, tensor_ndim(like), tensor_shape(like));
    tensor_release(t);
    return *out != NULL;
}
