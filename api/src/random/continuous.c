/**
 * @file
 * @brief Lois continues : uniforme, normale et de Cauchy.
 */
#include "main.h"

/**
 * @brief Tire une valeur uniforme sur [low, low + width[.
 *
 * @param low Borne basse.
 * @param width Largeur de l'intervalle.
 * @return La valeur tirée.
 */
static double uniform_value(double low, double width)
{
    return low + width * random_next_double();
}

/**
 * @brief Tire une valeur de la loi de Cauchy.
 *
 * @param x0 Position du pic.
 * @param gamma Demi-largeur à mi-hauteur.
 * @return La valeur tirée.
 */
static double cauchy_value(double x0, double gamma)
{
    return x0 + gamma * tan(RANDOM_TWO_PI / 2 * (random_next_double() - 0.5));
}

/**
 * @brief Crée un tenseur flottant rempli par un générateur.
 *
 * @param caller Nom de la fonction appelante, pour les messages d'erreur.
 * @param ndim Nombre de dimensions.
 * @param shape Taille de chaque dimension.
 * @param dtype DT_FLOAT32 ou DT_FLOAT64.
 * @param gen Générateur appelé pour chaque élément.
 * @param a Premier paramètre passé à gen.
 * @param b Second paramètre passé à gen.
 * @return Un nouveau tenseur, ou NULL en cas d'échec.
 */
static tensor_t *fill_float(const char *caller, uint8_t ndim, const uint64_t *shape,
    dtype_t dtype, double (*gen)(double, double), double a, double b)
{
    tensor_t *tensor;
    char *data;
    size_t size;
    size_t numel;

    if (!dtype_is_valid(caller, dtype))
        return NULL;
    if (!dtype_is_float(dtype)){
        set_error("%s: dtype %s is not a float type", caller, dtype_name(dtype));
        return NULL;
    }
    tensor = tensor_new(ndim, shape, dtype);
    if (!tensor)
        return NULL;
    data = tensor_data(tensor);
    size = dtype_size(dtype);
    numel = tensor_numel(tensor);
    for (size_t i = 0; i < numel; i++)
        tensor_store_value(data + i * size, dtype, 0, gen(a, b));
    return tensor;
}

/**
 * @brief Crée un tenseur de réels uniformes sur [low, high[.
 *
 * @param ndim Nombre de dimensions.
 * @param shape Taille de chaque dimension.
 * @param dtype DT_FLOAT32 ou DT_FLOAT64.
 * @param low Borne basse.
 * @param high Borne haute, strictement supérieure à low.
 * @return Un nouveau tenseur, ou NULL en cas d'échec.
 * @note Dans un type flottant, l'arrondi peut atteindre high.
 */
tensor_t *random_uniform(uint8_t ndim, const uint64_t *shape, dtype_t dtype,
    double low, double high)
{
    if (!(low < high) || !isfinite(high - low)){
        set_error("random_uniform: need finite bounds with low (%g) less than high (%g)",
            low, high);
        return NULL;
    }
    return fill_float("random_uniform", ndim, shape, dtype, uniform_value, low, high - low);
}

/**
 * @brief Crée un tenseur de réels de loi normale.
 *
 * @param ndim Nombre de dimensions.
 * @param shape Taille de chaque dimension.
 * @param dtype DT_FLOAT32 ou DT_FLOAT64.
 * @param mean Moyenne.
 * @param std Écart-type, positif ou nul.
 * @return Un nouveau tenseur, ou NULL en cas d'échec.
 */
tensor_t *random_normal(uint8_t ndim, const uint64_t *shape, dtype_t dtype,
    double mean, double std)
{
    tensor_t *tensor;
    char *data;
    size_t size;
    size_t numel;

    if (!isfinite(mean) || !isfinite(std) || std < 0){
        set_error("random_normal: need a finite mean and a finite std >= 0 (got %g and %g)",
            mean, std);
        return NULL;
    }
    tensor = random_randn(ndim, shape, dtype);
    if (!tensor)
        return NULL;
    data = tensor_data(tensor);
    size = dtype_size(dtype);
    numel = tensor_numel(tensor);
    for (size_t i = 0; i < numel; i++){
        double z = dtype == DT_FLOAT32 ? *(float *)(data + i * size)
            : *(double *)(data + i * size);

        tensor_store_value(data + i * size, dtype, 0, mean + std * z);
    }
    return tensor;
}

/**
 * @brief Crée un tenseur de réels de loi de Cauchy.
 *
 * @param ndim Nombre de dimensions.
 * @param shape Taille de chaque dimension.
 * @param dtype DT_FLOAT32 ou DT_FLOAT64.
 * @param x0 Position du pic.
 * @param gamma Demi-largeur à mi-hauteur, strictement positive.
 * @return Un nouveau tenseur, ou NULL en cas d'échec.
 * @note La loi n'a ni moyenne ni variance : des valeurs très grandes sont normales.
 */
tensor_t *random_cauchy(uint8_t ndim, const uint64_t *shape, dtype_t dtype,
    double x0, double gamma)
{
    if (!isfinite(x0) || !isfinite(gamma) || gamma <= 0){
        set_error("random_cauchy: need a finite x0 and a finite gamma > 0 (got %g and %g)",
            x0, gamma);
        return NULL;
    }
    return fill_float("random_cauchy", ndim, shape, dtype, cauchy_value, x0, gamma);
}
