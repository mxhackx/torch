/**
 * @file
 * @brief Variables aléatoires discrètes : espérance, variance, répartition, moments.
 */
#include "main.h"

/**
 * @brief Charge et vérifie une variable aléatoire discrète.
 * @param caller Nom de la fonction publique, pour les erreurs.
 * @param values Les valeurs prises.
 * @param probs Leurs probabilités (de somme 1), de même taille.
 * @param v Reçoit la copie float64 des valeurs (à libérer).
 * @param p Reçoit la copie float64 des probabilités (à libérer).
 * @return true si tout convient, false sinon (set_error) : rien n'est alors à libérer.
 */
static bool load_variable(const char *caller, const tensor_t *values, const tensor_t *probs,
                          tensor_t **v, tensor_t **p)
{
    size_t n = 0;
    size_t m = 0;

    *v = proba_load(caller, values, &n);
    *p = *v ? proba_load(caller, probs, &m) : NULL;
    if (*p && n != m)
        set_error("%s: values and probabilities must have the same size, got %zu and %zu", caller, n, m);
    else if (*p && proba_check_distribution(caller, tensor_data(*p), m))
        return true;
    tensor_release(*v);
    tensor_release(*p);
    *v = NULL;
    *p = NULL;
    return false;
}

/**
 * @brief Somme pondérée p (x - center)^order, ou p 1[x <= limit] si order est négatif.
 * @param v Les valeurs.
 * @param p Leurs probabilités.
 * @param n Nombre de valeurs.
 * @param center Centre du moment.
 * @param order Ordre du moment (0 ou plus).
 * @return Le moment d'ordre order autour de center.
 */
static double weighted_moment(const double *v, const double *p, size_t n, double center,
                              int64_t order)
{
    double sum = 0.0;

    for (size_t i = 0; i < n; i++)
        sum += p[i] * pow(v[i] - center, (double)order);
    return sum;
}

/**
 * @brief Espérance E[X] = somme x p(x).
 * @param values Les valeurs prises.
 * @param probs Leurs probabilités, de somme 1.
 * @return L'espérance, ou NaN (set_error).
 */
double proba_expectation(const tensor_t *values, const tensor_t *probs)
{
    tensor_t *v;
    tensor_t *p;
    double mean;

    if (!load_variable("proba_expectation", values, probs, &v, &p))
        return NAN;
    mean = weighted_moment(tensor_data(v), tensor_data(p), tensor_numel(v), 0.0, 1);
    tensor_release(v);
    tensor_release(p);
    return mean;
}

/**
 * @brief Variance Var[X] = somme p(x) (x - E[X])².
 * @param values Les valeurs prises.
 * @param probs Leurs probabilités, de somme 1.
 * @return La variance, ou NaN (set_error).
 */
double proba_variance(const tensor_t *values, const tensor_t *probs)
{
    tensor_t *v;
    tensor_t *p;
    double mean;
    double var;

    if (!load_variable("proba_variance", values, probs, &v, &p))
        return NAN;
    mean = weighted_moment(tensor_data(v), tensor_data(p), tensor_numel(v), 0.0, 1);
    var = weighted_moment(tensor_data(v), tensor_data(p), tensor_numel(v), mean, 2);
    tensor_release(v);
    tensor_release(p);
    return var;
}

/**
 * @brief Fonction de répartition F(x) = P(X <= x).
 * @param values Les valeurs prises.
 * @param probs Leurs probabilités, de somme 1.
 * @param x Le point où on évalue F.
 * @return F(x), ou NaN (set_error).
 */
double proba_cdf(const tensor_t *values, const tensor_t *probs, double x)
{
    tensor_t *v;
    tensor_t *p;
    double sum = 0.0;

    if (!load_variable("proba_cdf", values, probs, &v, &p))
        return NAN;
    for (size_t i = 0; i < tensor_numel(v); i++)
        sum += ((double *)tensor_data(v))[i] <= x ? ((double *)tensor_data(p))[i] : 0.0;
    tensor_release(v);
    tensor_release(p);
    return sum > 1.0 ? 1.0 : sum;
}

/**
 * @brief Moment d'ordre donné autour d'un centre : E[(X - center)^order].
 * @param values Les valeurs prises.
 * @param probs Leurs probabilités, de somme 1.
 * @param order Ordre du moment, positif ou nul.
 * @param center Centre (0 pour un moment brut, E[X] pour un moment centré).
 * @return Le moment, ou NaN (set_error).
 */
double proba_moment(const tensor_t *values, const tensor_t *probs, int64_t order, double center)
{
    tensor_t *v;
    tensor_t *p;
    double moment;

    if (order < 0){
        set_error("proba_moment: order must not be negative, got %" PRId64, order);
        return NAN;
    }
    if (!load_variable("proba_moment", values, probs, &v, &p))
        return NAN;
    moment = weighted_moment(tensor_data(v), tensor_data(p), tensor_numel(v), center, order);
    tensor_release(v);
    tensor_release(p);
    return moment;
}
