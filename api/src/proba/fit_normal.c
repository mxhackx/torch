/**
 * @file
 * @brief Ajustement d'une loi normale à des données groupées en classes.
 */
#include "main.h"

/**
 * @brief Vérifie bornes croissantes et effectifs positifs, et calcule leur total.
 * @param e Les bornes (m + 1).
 * @param c Les effectifs (m).
 * @param m Nombre de classes.
 * @param total Reçoit l'effectif total.
 * @return true si valides, false sinon (set_error).
 */
static bool check_classes(const double *e, const double *c, size_t m, double *total)
{
    *total = 0.0;
    for (size_t i = 0; i < m; i++){
        if (!(e[i] < e[i + 1]) || !(c[i] >= 0.0)){
            set_error("proba_fit_normal: edges must increase and counts must not be negative (class %zu)", i);
            return false;
        }
        *total += c[i];
    }
    if (!(*total > 0.0)){
        set_error("proba_fit_normal: the counts must not all be zero");
        return false;
    }
    return true;
}

/**
 * @brief Moyenne et écart type (divisé par n) des classes, représentées par leur centre.
 * @param e Les bornes (m + 1).
 * @param c Les effectifs (m).
 * @param m Nombre de classes.
 * @param total Effectif total.
 * @param sigma Reçoit l'écart type.
 * @return La moyenne.
 */
static double class_moments(const double *e, const double *c, size_t m, double total, double *sigma)
{
    double mean = 0.0;
    double var = 0.0;

    for (size_t i = 0; i < m; i++)
        mean += c[i] * (e[i] + e[i + 1]) / 2.0;
    mean /= total;
    for (size_t i = 0; i < m; i++){
        double d = (e[i] + e[i + 1]) / 2.0 - mean;

        var += c[i] * d * d;
    }
    *sigma = sqrt(var / total);
    return mean;
}

/**
 * @brief Effectifs théoriques par classe : total (F(borne haute) - F(borne basse)).
 * @param e Les bornes (m + 1).
 * @param m Nombre de classes.
 * @param total Effectif total.
 * @param mu Moyenne.
 * @param sigma Écart type, strictement positif.
 * @return Un tenseur float64 (m), ou NULL.
 */
static tensor_t *class_expected(const double *e, size_t m, double total, double mu, double sigma)
{
    uint64_t shape = m;
    tensor_t *out = tensor_zeros(1, &shape, DT_FLOAT64);

    for (size_t i = 0; out && i < m; i++)
        ((double *)tensor_data(out))[i] = total * (proba_normal_cdf(e[i + 1], mu, sigma)
                                                   - proba_normal_cdf(e[i], mu, sigma));
    return out;
}

/**
 * @brief Charge les bornes et effectifs et vérifie leur cohérence.
 * @param edges Les bornes (m + 1).
 * @param counts Les effectifs (m).
 * @param e Reçoit la copie float64 des bornes.
 * @param c Reçoit la copie float64 des effectifs.
 * @param total Reçoit l'effectif total.
 * @return true si valides (rien à libérer sinon), false sinon (set_error).
 */
static bool load_classes(const tensor_t *edges, const tensor_t *counts, tensor_t **e, tensor_t **c,
                         double *total)
{
    size_t n = 0;
    size_t m = 0;

    *e = proba_load("proba_fit_normal", edges, &n);
    *c = *e ? proba_load("proba_fit_normal", counts, &m) : NULL;
    if (*c && n != m + 1)
        set_error("proba_fit_normal: need one more edge than counts, got %zu edges and %zu counts", n, m);
    else if (*c && check_classes(tensor_data(*e), tensor_data(*c), m, total))
        return true;
    tensor_release(*e);
    tensor_release(*c);
    return false;
}

/**
 * @brief Ajuste une loi normale à des données groupées en classes.
 * @param edges Les m + 1 bornes croissantes des classes.
 * @param counts Les m effectifs.
 * @param mu Reçoit la moyenne estimée (centres de classe).
 * @param sigma Reçoit l'écart type estimé (maximum de vraisemblance, divisé par n).
 * @param expected Reçoit les effectifs théoriques par classe (tenseur float64 à libérer), ou NULL.
 * @return true en cas de succès, false sinon (set_error).
 */
bool proba_fit_normal(const tensor_t *edges, const tensor_t *counts, double *mu, double *sigma,
                      tensor_t **expected)
{
    tensor_t *e;
    tensor_t *c;
    double total;
    size_t m;

    if (!mu || !sigma){
        set_error("proba_fit_normal: mu and sigma must not be NULL");
        return false;
    }
    if (!load_classes(edges, counts, &e, &c, &total))
        return false;
    m = tensor_numel(c);
    *mu = class_moments(tensor_data(e), tensor_data(c), m, total, sigma);
    if (!(*sigma > 0.0))
        set_error("proba_fit_normal: the estimated sigma is 0, no normal law can be fitted");
    else if (expected)
        *expected = class_expected(tensor_data(e), m, total, *mu, *sigma);
    tensor_release(e);
    tensor_release(c);
    return *sigma > 0.0 && (!expected || *expected);
}
