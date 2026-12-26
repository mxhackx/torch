/**
 * @file
 * @brief Cumuls le long d'un axe : somme, produit, maximum, minimum et somme décroissante.
 */
#include "main.h"

/**
 * @brief Cumul d'une ligne flottante (somme ou produit), en double.
 *
 * @param src Ligne source.
 * @param dst Ligne float64 destination.
 * @param n Longueur de la ligne.
 * @param dtype Dtype de la source.
 * @param op CUM_SUM ou CUM_PROD.
 * @param reverse true pour cumuler depuis la fin.
 */
static void scan_float(const char *src, double *dst, size_t n, dtype_t dtype, cum_t op, bool reverse)
{
    size_t size = dtype_size(dtype);
    double acc = op == CUM_SUM ? 0.0 : 1.0;
    size_t at;

    for (size_t k = 0; k < n; k++){
        at = reverse ? n - 1 - k : k;
        acc = op == CUM_SUM ? acc + READ_AS(double, src + at * size, dtype) : acc * READ_AS(double, src + at * size, dtype);
        dst[at] = acc;
    }
}

/**
 * @brief Cumul d'une ligne entière (somme ou produit), en int64 avec repli modulo 2^64.
 *
 * @param src Ligne source.
 * @param dst Ligne int64 destination.
 * @param n Longueur de la ligne.
 * @param dtype Dtype de la source.
 * @param op CUM_SUM ou CUM_PROD.
 * @param reverse true pour cumuler depuis la fin.
 * @note Un dépassement reboucle, sans comportement indéfini.
 */
static void scan_int(const char *src, int64_t *dst, size_t n, dtype_t dtype, cum_t op, bool reverse)
{
    size_t size = dtype_size(dtype);
    uint64_t acc = op == CUM_SUM ? 0 : 1;
    uint64_t x;
    size_t at;

    for (size_t k = 0; k < n; k++){
        at = reverse ? n - 1 - k : k;
        x = (uint64_t)READ_AS(int64_t, src + at * size, dtype);
        acc = op == CUM_SUM ? acc + x : acc * x;
        dst[at] = (int64_t)acc;
    }
}

/**
 * @brief Maximum ou minimum courant d'une ligne, dans le dtype de la source.
 *
 * @param src Ligne source.
 * @param dst Ligne destination, même dtype.
 * @param n Longueur de la ligne.
 * @param dtype Dtype de la source.
 * @param op CUM_MAX ou CUM_MIN.
 * @note Un NaN reste le maximum ou le minimum une fois rencontré.
 */
static void scan_pick(const char *src, char *dst, size_t n, dtype_t dtype, cum_t op)
{
    size_t size = dtype_size(dtype);
    const char *best = src;
    double a;
    double b;

    for (size_t i = 0; i < n; i++){
        a = READ_AS(double, src + i * size, dtype);
        b = READ_AS(double, best, dtype);
        if (b == b && (a != a || (op == CUM_MAX ? a > b : a < b)))
            best = src + i * size;
        memcpy(dst + i * size, best, size);
    }
}

/**
 * @brief Cumule le tenseur le long d'un axe.
 *
 * @param caller Nom de la fonction publique, pour les messages d'erreur.
 * @param tensor Tenseur source.
 * @param axis Axe, négatif depuis la fin.
 * @param op Opération de cumul.
 * @param reverse true pour cumuler depuis la fin de l'axe.
 * @return Un tenseur de la même shape, ou NULL en cas d'échec.
 * @note Somme et produit donnent float64 (source flottante) ou int64 (source
 * entière) ; maximum et minimum gardent le dtype de la source.
 */
static tensor_t *cumulate(const char *caller, const tensor_t *tensor, int axis, cum_t op, bool reverse)
{
    tensor_t *rows;
    tensor_t *res = NULL;
    tensor_t *out = NULL;
    dtype_t type;
    size_t n;
    const char *src;
    char *dst;

    if (!stats_check_axis(caller, tensor, &axis))
        return NULL;
    if (tensor_is_empty(tensor))
        return tensor_clone(tensor);
    rows = stats_axis_last(tensor, axis);
    type = op >= CUM_MAX ? tensor->dtype : (dtype_is_float(tensor->dtype) ? DT_FLOAT64 : DT_INT64);
    if (rows)
        res = tensor_new(rows->ndim, rows->shape, type);
    if (res){
        n = rows->shape[rows->ndim - 1];
        src = tensor_const_data(rows);
        dst = tensor_data(res);
        for (size_t line = 0; line < tensor_numel(rows) / n; line++){
            if (op >= CUM_MAX)
                scan_pick(src + line * n * dtype_size(tensor->dtype), dst + line * n * dtype_size(type), n, tensor->dtype, op);
            else if (type == DT_FLOAT64)
                scan_float(src + line * n * dtype_size(tensor->dtype), (double *)dst + line * n, n, tensor->dtype, op, reverse);
            else
                scan_int(src + line * n * dtype_size(tensor->dtype), (int64_t *)dst + line * n, n, tensor->dtype, op, reverse);
        }
        out = stats_axis_back(res, axis);
    }
    tensor_release(rows);
    tensor_release(res);
    return out;
}

/**
 * @brief Somme cumulée y_i = x_1 + … + x_i.
 *
 * @param tensor Tenseur source.
 * @param axis Axe, négatif depuis la fin.
 * @return Un nouveau tenseur float64 ou int64, ou NULL en cas d'échec.
 */
tensor_t *stats_cumsum(const tensor_t *tensor, int axis)
{
    return cumulate("stats_cumsum", tensor, axis, CUM_SUM, false);
}

/**
 * @brief Produit cumulé y_i = x_1 · … · x_i.
 *
 * @param tensor Tenseur source.
 * @param axis Axe, négatif depuis la fin.
 * @return Un nouveau tenseur float64 ou int64, ou NULL en cas d'échec.
 */
tensor_t *stats_cumprod(const tensor_t *tensor, int axis)
{
    return cumulate("stats_cumprod", tensor, axis, CUM_PROD, false);
}

/**
 * @brief Maximum des i premiers éléments.
 *
 * @param tensor Tenseur source.
 * @param axis Axe, négatif depuis la fin.
 * @return Un nouveau tenseur de même dtype, ou NULL en cas d'échec.
 */
tensor_t *stats_cummax(const tensor_t *tensor, int axis)
{
    return cumulate("stats_cummax", tensor, axis, CUM_MAX, false);
}

/**
 * @brief Minimum des i premiers éléments.
 *
 * @param tensor Tenseur source.
 * @param axis Axe, négatif depuis la fin.
 * @return Un nouveau tenseur de même dtype, ou NULL en cas d'échec.
 */
tensor_t *stats_cummin(const tensor_t *tensor, int axis)
{
    return cumulate("stats_cummin", tensor, axis, CUM_MIN, false);
}

/**
 * @brief Effectifs cumulés décroissants n_i + n_(i+1) + … + n_dernier.
 *
 * @param counts Effectifs.
 * @param axis Axe, négatif depuis la fin.
 * @return Un nouveau tenseur float64 ou int64, ou NULL en cas d'échec.
 */
tensor_t *stats_cumsum_desc(const tensor_t *counts, int axis)
{
    return cumulate("stats_cumsum_desc", counts, axis, CUM_SUM, true);
}
