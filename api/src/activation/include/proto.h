/**
 * @file
 * @brief Prototypes du module activation : fonctions d'activation et dérivées.
 */
#ifndef ACTIVATION_PROTO_H
    #define ACTIVATION_PROTO_H
    #include "struct.h"

/*
 * Convention. Le résultat est un nouveau tenseur (à libérer avec tensor_release)
 * de la forme de x, de dtype float32 si x l'est, float64 sinon, ou NULL avec
 * set_error. Les calculs sont faits en float64.
 *
 * Activations élément par élément :
 *   activation_xxx(x, [paramètres])       f(x)
 *   activation_xxx_grad(x, [paramètres])  f'(x), élément par élément
 * f'(x) n'est pas multiplié par un gradient amont : c'est le rôle d'autograd.
 *
 * Activations sur la dernière dimension (softmax, log_softmax) :
 *   activation_xxx(x)                 la valeur
 *   activation_xxx_grad(x, upstream)  le produit jacobienne-vecteur : upstream a la
 *                                     forme de x, le résultat aussi. La jacobienne
 *                                     n x n n'est jamais construite.
 */

API tensor_t *activation_identity(const tensor_t *x);
API tensor_t *activation_identity_grad(const tensor_t *x);
API tensor_t *activation_relu(const tensor_t *x);
API tensor_t *activation_relu_grad(const tensor_t *x);
API tensor_t *activation_sigmoid(const tensor_t *x);
API tensor_t *activation_sigmoid_grad(const tensor_t *x);
API tensor_t *activation_tanh(const tensor_t *x);
API tensor_t *activation_tanh_grad(const tensor_t *x);
API tensor_t *activation_gelu(const tensor_t *x);
API tensor_t *activation_gelu_grad(const tensor_t *x);
/* alpha : pente pour x < 0, fini */
API tensor_t *activation_leaky_relu(const tensor_t *x, double alpha);
API tensor_t *activation_leaky_relu_grad(const tensor_t *x, double alpha);
/* alpha : amplitude pour x < 0, finie */
API tensor_t *activation_elu(const tensor_t *x, double alpha);
API tensor_t *activation_elu_grad(const tensor_t *x, double alpha);

/* La dernière dimension est celle des classes ; x est fini */
API tensor_t *activation_softmax(const tensor_t *x);
API tensor_t *activation_softmax_grad(const tensor_t *x, const tensor_t *upstream);
API tensor_t *activation_log_softmax(const tensor_t *x);
API tensor_t *activation_log_softmax_grad(const tensor_t *x, const tensor_t *upstream);

/* Internes, sans API */

/* Vérifie qu'un tenseur est utilisable et non vide */
bool activation_check_input(const char *caller, const tensor_t *x);
/* Crée un tenseur float32 (si like l'est) ou float64 avec ces valeurs */
tensor_t *activation_make(dtype_t like, uint8_t ndim, const uint64_t *shape, const double *values);
/* Somme des exp(v - max) d'une ligne ; max reçoit le maximum de la ligne */
double activation_sum_exp(const double *row, size_t n, double *max);
/* Applique un terme à chaque élément : la valeur, ou la dérivée si want_grad */
tensor_t *activation_elementwise(const char *caller, const tensor_t *x, activation_term_fn fn,
                                 const double *params, bool want_grad);
/* Applique une fonction à chaque ligne (dernière dimension) ; upstream peut être NULL */
tensor_t *activation_rowwise(const char *caller, const tensor_t *x, const tensor_t *upstream,
                             activation_row_fn fn);

#endif
