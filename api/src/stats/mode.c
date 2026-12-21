/**
 * @file
 * @brief Valeur la plus fréquente d'un tenseur, le long d'un axe.
 */
#include "main.h"

/**
 * @brief Compare deux entiers 64 bits, pour qsort.
 *
 * @param a Adresse du premier entier.
 * @param b Adresse du second entier.
 * @return Négatif, nul ou positif selon l'ordre croissant.
 */
static int cmp_i64(const void *a, const void *b)
{
    int64_t x = *(const int64_t *)a;
    int64_t y = *(const int64_t *)b;

    return (x > y) - (x < y);
}

/**
 * @brief Compare deux flottants, pour qsort ; les NaN sont rangés à la fin.
 *
 * @param a Adresse du premier flottant.
 * @param b Adresse du second flottant.
 * @return Négatif, nul ou positif selon l'ordre croissant.
 * @note Deux NaN sont considérés comme égaux.
 */
static int cmp_f64(const void *a, const void *b)
{
    double x = *(const double *)a;
    double y = *(const double *)b;

    if (x != x || y != y)
        return (x != x) - (y != y);
    return (x > y) - (x < y);
}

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
 * @brief Rend une copie contiguë où l'axe voulu est la dernière dimension.
 *
 * @param tensor Tenseur source.
 * @param axis Axe positif.
 * @return La copie, ou NULL en cas d'échec. Chaque ligne de l'axe est alors
 * contiguë, dans l'ordre des autres dimensions.
 */
static tensor_t *axis_last(const tensor_t *tensor, int axis)
{
    uint8_t dims[MAX_NDIM] = {0};
    uint8_t n = 0;
    tensor_t *moved;
    tensor_t *rows = NULL;

    for (int d = 0; d < tensor->ndim; d++)
        if (d != axis)
            dims[n++] = d;
    dims[n] = axis;
    moved = tensor_permute(tensor, dims);
    if (moved)
        rows = tensor_contiguous(moved);
    tensor_release(moved);
    return rows;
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
    qsort(buffer, count, 8, is_float ? cmp_f64 : cmp_i64);
    best = best_run(buffer, count, is_float ? cmp_f64 : cmp_i64);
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

    if (!check_reduce("stats_mode", tensor, &axis, REDUCE_MAX))
        return NULL;
    for (int d = 0; d < tensor->ndim; d++)
        if (d != axis || keepdim)
            shape[ndim++] = d == axis ? 1 : tensor->shape[d];
    rows = axis_last(tensor, axis);
    out = rows ? tensor_new(ndim, shape, ndim, tensor->dtype) : NULL;
    buffer = out ? malloc(tensor->shape[axis] * 8) : NULL;
    if (out && !buffer)
        set_error("stats_mode: out of memory");
    for (size_t r = 0; buffer && r < tensor_numel(out); r++)
        mode_row((const char *)tensor_const_data(rows)
            + r * tensor->shape[axis] * dtype_size(tensor->dtype),
            tensor->shape[axis], tensor->dtype, buffer,
            (char *)storage_data(out->storage) + r * dtype_size(tensor->dtype));
    free(buffer);
    tensor_release(rows);
    if (out && !buffer){
        tensor_release(out);
        out = NULL;
    }
    return out;
}
