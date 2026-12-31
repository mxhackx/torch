/**
 * @file
 * @brief Tirage uniforme sur [0, 1[.
 */
#include "main.h"

/**
 * @brief Tire un réel uniforme sur [0, 1[ pour un type flottant.
 *
 * @param dtype DT_FLOAT32 ou DT_FLOAT64.
 * @return La valeur tirée.
 * @note Garde 24 bits pour float32 et 53 pour float64 : sans cela, l'arrondi
 * d'un tirage de 53 bits en float32 pourrait donner exactement 1.
 */
static double unit_value(dtype_t dtype)
{
    uint64_t bits = random_next_u64();

    if (dtype == DT_FLOAT32)
        return (double)(bits >> 40) * 0x1.0p-24;
    return (double)(bits >> 11) * 0x1.0p-53;
}



/**
 * @brief Crée un tenseur de réels uniformes sur [0, 1[.
 *
 * @param ndim Nombre de dimensions.
 * @param shape Taille de chaque dimension.
 * @param dtype DT_FLOAT32 ou DT_FLOAT64.
 * @return Un nouveau tenseur, ou NULL en cas d'échec.
 */
tensor_t *random_rand(uint8_t ndim, const uint64_t *shape, dtype_t dtype)
{
    tensor_t *tensor;
    char *data;
    size_t size;

    if (!dtype_is_valid("random_rand", dtype))
        return NULL;
    if (!dtype_is_float(dtype)){
        set_error("random_rand: dtype %s is not a float type", dtype_name(dtype));
        return NULL;
    }
    tensor = tensor_new(ndim, shape, dtype);
    if (!tensor)
        return NULL;
    data = tensor_data(tensor);
    size = dtype_size(dtype);
    for (size_t i = 0; i < tensor_numel(tensor); i++)
        tensor_store_value(data + i * size, dtype, 0, unit_value(dtype));
    return tensor;
}

static void normal_pair(double *z0, double *z1)
{
    double u1 = ((random_next_u64() >> 11) + 1) * 0x1.0p-53;   /* ]0, 1] */
    double u2 = (random_next_u64() >> 11) * 0x1.0p-53;         /* [0, 1[ */
    double r = sqrt(-2.0 * log(u1));
    double angle = RANDOM_TWO_PI * u2;

    *z0 = r * cos(angle);
    *z1 = r * sin(angle);
}

tensor_t *random_randn(uint8_t ndim, const uint64_t *shape, dtype_t dtype)
{
    tensor_t *tensor;
    char *data;
    size_t size;
    double z0;
    double z1;
    size_t numel;

    if (!dtype_is_valid("random_randn", dtype))
        return NULL;
    if (!dtype_is_float(dtype)){
        set_error("random_randn: dtype %s is not a float type", dtype_name(dtype));
        return NULL;
    }
    tensor = tensor_new(ndim, shape, dtype);
    if (!tensor)
        return NULL;
    data = tensor_data(tensor);
    size = dtype_size(dtype);
    numel = tensor_numel(tensor);
    for (size_t i = 0; i < numel; i += 2){
        normal_pair(&z0, &z1);
        tensor_store_value(data + i * size, dtype, 0, z0);
        if (i + 1 < numel)
            tensor_store_value(data + (i + 1) * size, dtype, 0, z1);
    }
    return tensor;
}

tensor_t *random_randint(uint8_t ndim, const uint64_t *shape, int64_t low, int64_t high)
{
    tensor_t *tensor;
    char *data;
    size_t size;
    size_t numel;
    uint64_t range;

    if (low >= high){
        set_error("random_randint: low (%" PRId64 ") must be less than high (%" PRId64 ")", low, high);
        return NULL;
    }
    tensor = tensor_new(ndim, shape, DT_INT64);
    if (!tensor)
        return NULL;
    range = (uint64_t)high - (uint64_t)low;
    data = tensor_data(tensor);
    size = dtype_size(DT_INT64);
    numel = tensor_numel(tensor);
    for (size_t i = 0; i < numel; i++){
        uint64_t r = random_below(range);
        int64_t value = (int64_t)(r + (uint64_t)low);

        tensor_store_value(data + i * size, DT_INT64, value, 0.0f);
    }
    return tensor;
}