/**
 * @file
 * @brief Tri d'un tenseur le long d'un axe : valeurs triées et indices de tri.
 */
#include "main.h"

/**
 * @brief Inverse l'ordre d'une série de paires.
 *
 * @param pairs Paires.
 * @param count Nombre de paires.
 */
static void reverse_range(stats_pair_t *pairs, size_t count)
{
    for (size_t i = 0; i < count / 2; i++){
        stats_pair_t tmp = pairs[i];

        pairs[i] = pairs[count - 1 - i];
        pairs[count - 1 - i] = tmp;
    }
}

/**
 * @brief Remet dans l'ordre d'origine les paires de même valeur.
 *
 * @param pairs Paires triées, puis inversées.
 * @param count Nombre de paires.
 * @param is_float true si les valeurs sont des flottants.
 * @note Après l'inversion d'un tri croissant stable, les valeurs égales sont à
 * l'envers : cette fonction les remet dans leur ordre d'origine.
 */
static void reverse_ties(stats_pair_t *pairs, size_t count, bool is_float)
{
    size_t start = 0;

    for (size_t i = 1; i <= count; i++){
        if (i < count && (is_float ? stats_cmp_f64(&pairs[i].key, &pairs[start].key)
            : stats_cmp_i64(&pairs[i].key, &pairs[start].key)) == 0)
            continue;
        reverse_range(pairs + start, i - start);
        start = i;
    }
}

/**
 * @brief Trie une ligne et écrit ses valeurs triées.
 *
 * @param row Premier élément de la ligne, contiguë.
 * @param count Nombre d'éléments.
 * @param dtype Dtype de la ligne et du résultat.
 * @param descending true pour l'ordre décroissant.
 * @param buffer Espace de travail de count * 8 octets au moins.
 * @param dst Adresse du premier élément écrit.
 */
static void sort_values_row(const char *row, size_t count, dtype_t dtype,
    bool descending, void *buffer, char *dst)
{
    bool is_float = dtype_is_float(dtype);
    size_t size = dtype_size(dtype);
    int64_t *ints = buffer;
    double *floats = buffer;

    for (size_t k = 0; k < count; k++){
        if (is_float)
            floats[k] = READ_AS(double, row + k * size, dtype);
        else
            ints[k] = READ_AS(int64_t, row + k * size, dtype);
    }
    qsort(buffer, count, 8, is_float ? stats_cmp_f64 : stats_cmp_i64);
    for (size_t k = 0; k < count; k++){
        size_t from = descending ? count - 1 - k : k;

        if (is_float)
            tensor_store_value(dst + k * size, dtype, 0, floats[from]);
        else
            tensor_store_value(dst + k * size, dtype, ints[from], (double)ints[from]);
    }
}

/**
 * @brief Écrit les positions qui trient une ligne.
 *
 * @param row Premier élément de la ligne, contiguë.
 * @param count Nombre d'éléments.
 * @param dtype Dtype de la ligne.
 * @param descending true pour l'ordre décroissant.
 * @param buffer Espace de travail de count paires.
 * @param dst Adresse du premier int64 écrit.
 * @note Le tri est stable : des valeurs égales gardent leur ordre d'origine,
 * même en ordre décroissant.
 */
static void sort_indices_row(const char *row, size_t count, dtype_t dtype,
    bool descending, void *buffer, char *dst)
{
    bool is_float = dtype_is_float(dtype);
    size_t size = dtype_size(dtype);
    stats_pair_t *pairs = buffer;

    for (size_t k = 0; k < count; k++){
        pairs[k].index = (int64_t)k;
        if (is_float)
            pairs[k].key.f = READ_AS(double, row + k * size, dtype);
        else
            pairs[k].key.i = READ_AS(int64_t, row + k * size, dtype);
    }
    qsort(pairs, count, sizeof(*pairs), is_float ? stats_cmp_pair_f : stats_cmp_pair_i);
    if (descending){
        reverse_range(pairs, count);
        reverse_ties(pairs, count, is_float);
    }
    for (size_t k = 0; k < count; k++)
        tensor_store_value(dst + k * 8, DT_INT64, pairs[k].index, (double)pairs[k].index);
}

/**
 * @brief Trie chaque ligne d'un axe et rend les valeurs ou les indices.
 *
 * @param caller Nom de la fonction publique, pour le message d'erreur.
 * @param tensor Tenseur source.
 * @param axis Axe, négatif depuis la fin.
 * @param descending true pour l'ordre décroissant.
 * @param indices true pour rendre les positions (int64), false pour les valeurs.
 * @return Un nouveau tenseur contigu de même shape, ou NULL en cas d'échec.
 */
static tensor_t *sort_along(const char *caller, const tensor_t *tensor, int axis,
    bool descending, bool indices)
{
    dtype_t out_dtype = indices ? DT_INT64 : tensor->dtype;
    tensor_t *rows;
    tensor_t *sorted = NULL;
    tensor_t *result = NULL;
    void *buffer = NULL;
    size_t count;

    if (!check_reduce(caller, tensor, &axis, REDUCE_SUM))
        return NULL;
    if (tensor_numel(tensor) == 0)
        return tensor_new(tensor->ndim, tensor->shape, out_dtype);
    count = tensor->shape[axis];
    rows = stats_axis_last(tensor, axis);
    if (rows)
        sorted = tensor_new(rows->ndim, rows->shape, out_dtype);
    if (sorted && !(buffer = malloc(count * sizeof(stats_pair_t))))
        set_error("%s: out of memory", caller);
    for (size_t r = 0; buffer && r < tensor_numel(rows) / count; r++)
        (indices ? sort_indices_row : sort_values_row)(
            (const char *)tensor_const_data(rows) + r * count * dtype_size(rows->dtype),
            count, rows->dtype, descending, buffer,
            (char *)storage_data(sorted->storage) + r * count * dtype_size(out_dtype));
    if (buffer)
        result = stats_axis_back(sorted, axis);
    free(buffer);
    tensor_release(sorted);
    tensor_release(rows);
    return result;
}

/**
 * @brief Valeurs triées le long d'un axe.
 *
 * @param tensor Tenseur source.
 * @param axis Axe, négatif depuis la fin.
 * @param descending true pour l'ordre décroissant.
 * @return Un nouveau tenseur de même shape et de même dtype, ou NULL en cas d'échec.
 * @note Les NaN sont à la fin en ordre croissant, au début en ordre décroissant.
 */
tensor_t *stats_sort(const tensor_t *tensor, int axis, bool descending)
{
    return sort_along("stats_sort", tensor, axis, descending, false);
}

/**
 * @brief Positions qui trient le tenseur le long d'un axe.
 *
 * @param tensor Tenseur source.
 * @param axis Axe, négatif depuis la fin.
 * @param descending true pour l'ordre décroissant.
 * @return Un nouveau tenseur int64 de même shape, ou NULL en cas d'échec.
 * @note Le tri est stable : des valeurs égales gardent leur ordre d'origine.
 */
tensor_t *stats_argsort(const tensor_t *tensor, int axis, bool descending)
{
    return sort_along("stats_argsort", tensor, axis, descending, true);
}
