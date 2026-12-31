/**
 * @file
 * @brief Logarithme d'une somme d'exponentielles, calculé sans débordement.
 */
#include <math.h>
#include <stdlib.h>
#include "main.h"

/**
 * @brief Calcule m + ln(somme de exp(x_i - m)) pour une ligne, avec m = max.
 *
 * @param row Début de la ligne.
 * @param count Nombre d'éléments, au moins 1.
 * @param dtype Dtype des éléments.
 * @return Le résultat. NaN si la ligne contient un NaN ; -inf si tous les
 * éléments valent -inf ; +inf si un élément vaut +inf.
 * @note Soustraire le maximum garde tous les exposants négatifs ou nuls : exp
 * ne déborde jamais, et le terme du maximum vaut exactement 1.
 */
static double logsumexp_row(const char *row, size_t count, dtype_t dtype)
{
    size_t size = dtype_size(dtype);
    double max = -INFINITY;
    double sum = 0;
    double x;

    for (size_t i = 0; i < count; i++){
        x = READ_AS(double, row + i * size, dtype);
        if (x != x)
            return NAN;
        if (x > max)
            max = x;
    }
    if (isinf(max))
        return max;
    for (size_t i = 0; i < count; i++)
        sum += exp(READ_AS(double, row + i * size, dtype) - max);
    return max + log(sum);
}

/**
 * @brief Calcule ln(somme de exp(x)) le long d'un axe, de façon stable.
 *
 * @param tensor Tenseur source.
 * @param axis Axe réduit, négatif depuis la fin.
 * @param keepdim true pour garder l'axe avec une taille de 1.
 * @return Un nouveau tenseur float32 pour une entrée float32, sinon float64,
 * ou NULL en cas d'échec.
 * @note Un axe de taille 0 est une erreur. Un NaN dans une ligne donne NaN.
 */
tensor_t *stats_logsumexp(const tensor_t *tensor, int axis, bool keepdim)
{
    uint64_t shape[MAX_NDIM] = {0};
    uint8_t ndim = 0;
    dtype_t out_dtype;
    tensor_t *rows;
    tensor_t *out;
    const char *rows_data;
    size_t count;
    size_t numel;

    if (!check_reduce("stats_logsumexp", tensor, &axis, REDUCE_MAX))
        return NULL;
    out_dtype = tensor->dtype == DT_FLOAT32 ? DT_FLOAT32 : DT_FLOAT64;
    for (int d = 0; d < tensor->ndim; d++)
        if (d != axis || keepdim)
            shape[ndim++] = d == axis ? 1 : tensor->shape[d];
    rows = stats_axis_last(tensor, axis);
    out = rows ? tensor_new(ndim, shape, out_dtype) : NULL;
    rows_data = rows ? tensor_const_data(rows) : NULL;
    count = tensor->shape[axis];
    numel = out ? tensor_numel(out) : 0;
    for (size_t r = 0; r < numel; r++)
        tensor_store_value((char *)storage_data(out->storage) + r * dtype_size(out_dtype),
            out_dtype, 0, logsumexp_row(rows_data + r * count * dtype_size(tensor->dtype),
                count, tensor->dtype));
    tensor_release(rows);
    return out;
}
