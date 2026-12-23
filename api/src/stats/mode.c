/**
 * @file
 * @brief Valeur la plus fréquente d'un tenseur, le long d'un axe.
 */
#include "main.h"
#include "include/proto.h"

/**
 * @brief Cherche la plus longue série de valeurs égales dans une ligne triée.
 *
 * @param sorted Valeurs triées, de 8 octets chacune.
 * @param count Nombre de valeurs, au moins 1.
 * @param cmp Comparaison utilisée pour le tri.
 * @return La position du début de la série. À égalité, la plus petite valeur.
 */
static size_t best_run(const char *sorted, size_t count,
    int (*cmp)(const void *, const void *))
{
    size_t best_start = 0;
    size_t best_len = 0;
    size_t start = 0;

    for (size_t i = 1; i <= count; i++){
        if (i < count && cmp(sorted + i * 8, sorted + start * 8) == 0)
            continue;
        if (i - start > best_len){
            best_len = i - start;
            best_start = start;
        }
        start = i;
    }
    return best_start;
}

/**
 * @brief Calcule le mode d'une ligne et l'écrit dans le résultat.
 *
 * @param row Premier élément de la ligne, contiguë.
 * @param count Nombre d'éléments, au moins 1.
 * @param dtype Dtype de la ligne et du résultat.
 * @param buffer Espace de travail de count * 8 octets.
 * @param dst Adresse du résultat.
 * @note Les entiers sont triés en int64, les flottants en double.
 */
static void mode_row(const char *row, size_t count, dtype_t dtype,
    void *buffer, char *dst)
{
    bool is_float = dtype_is_float(dtype);
    size_t size = dtype_size(dtype);
    int64_t *ints = buffer;
    double *floats = buffer;
    size_t best;

    for (size_t k = 0; k < count; k++){
        if (is_float)
            floats[k] = READ_AS(double, row + k * size, dtype);
        else
            ints[k] = READ_AS(int64_t, row + k * size, dtype);
    }
    qsort(buffer, count, 8, is_float ? stats_cmp_f64 : stats_cmp_i64);
    best = best_run(buffer, count, is_float ? stats_cmp_f64 : stats_cmp_i64);
    if (is_float)
        tensor_store_value(dst, dtype, 0, floats[best]);
    else
        tensor_store_value(dst, dtype, ints[best], (double)ints[best]);
}

/**
 * @brief Valeur la plus fréquente le long d'un axe.
 *
 * @param tensor Tenseur source.
 * @param axis Axe réduit, négatif depuis la fin.
 * @param keepdim true pour garder l'axe avec une taille de 1.
 * @return Un nouveau tenseur de même dtype, ou NULL en cas d'échec.
 * @note À égalité de fréquence, la plus petite valeur. Un NaN est une valeur
 * comme une autre, égale aux autres NaN, et se range après tous les nombres.
 * @note Un axe de taille 0 est une erreur.
 */
tensor_t *stats_mode(const tensor_t *tensor, int axis, bool keepdim)
{
    uint64_t shape[MAX_NDIM] = {0};
    uint8_t ndim = 0;
    tensor_t *rows;
    tensor_t *out;
    void *buffer;
    bool failed;
    size_t numel;
    const char *rows_data;

    if (!check_reduce("stats_mode", tensor, &axis, REDUCE_MAX))
        return NULL;
    for (int d = 0; d < tensor->ndim; d++)
        if (d != axis || keepdim)
            shape[ndim++] = d == axis ? 1 : tensor->shape[d];
    rows = stats_axis_last(tensor, axis);
    rows_data = rows ? tensor_const_data(rows) : NULL;
    out = rows ? tensor_new(ndim, shape, tensor->dtype) : NULL;
    buffer = out ? malloc(tensor->shape[axis] * 8) : NULL;
    numel = out ? tensor_numel(out) : 0;
    failed = out && !buffer;
    if (failed)
        set_error("stats_mode: out of memory");
    for (size_t r = 0; buffer && r < numel; r++)
        mode_row(rows_data + r * tensor->shape[axis] * dtype_size(tensor->dtype),
            tensor->shape[axis], tensor->dtype, buffer,
            (char *)storage_data(out->storage) + r * dtype_size(tensor->dtype));
    free(buffer);
    tensor_release(rows);
    if (failed){
        tensor_release(out);
        out = NULL;
    }
    return out;
}
