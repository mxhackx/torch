/**
 * @file
 * @brief Percentile le long d'un axe, avec cinq méthodes d'interpolation.
 */
#include "main.h"

/**
 * @brief Choisit le dtype du résultat selon la méthode.
 *
 * @param dtype Dtype du tenseur source.
 * @param method Méthode d'interpolation.
 * @return Le dtype de la source pour lower, higher et nearest (une valeur
 * existante) ; un flottant pour linear et midpoint.
 * @note int64 donne float64, les autres types donnent au moins float32.
 */
static dtype_t perc_dtype(dtype_t dtype, interp_t method)
{
    switch (method) {
        case INTERP_LOWER:
        case INTERP_HIGHER:
        case INTERP_NEAREST:
            return dtype;
        case INTERP_LINEAR:
        case INTERP_MIDPOINT:
            return dtype == DT_INT64 ? DT_FLOAT64 : dtype_promote(dtype, DT_FLOAT32);
        default:
            return DT_FLOAT64;
    }
}

/**
 * @brief Contrôle les arguments de stats_percentile et normalise l'axe.
 *
 * @param caller Nom de la fonction publique, pour le message d'erreur.
 * @param tensor Tenseur source.
 * @param p Percentile, entre 0 et 100.
 * @param method Méthode d'interpolation.
 * @param axis Axe, négatif depuis la fin ; reçoit l'axe positif.
 * @return true si tout est valide, false sinon (un message est écrit).
 */
static bool check_percentile(const char *caller, const tensor_t *tensor, double p, interp_t method, int *axis)
{
    if (!tensor_usable(caller, tensor))
        return false;
    if (tensor_is_empty(tensor)){
        set_error("%s: tensor is empty", caller);
        return false;
    }
    if (p != p || p > 100 || p < 0){
        set_error("%s: invalid p got %f must be between [0, 100]", caller, p);
        return false;
    }
    if ((unsigned)method >= INTERP_COUNT){
        set_error("%s: invalid method", caller);
        return false;
    }
    if (*axis < -tensor->ndim || *axis >= tensor->ndim){
        set_error("%s: invalid axis got %d must be between [%d, %d[", caller, *axis, -tensor->ndim, tensor->ndim);
        return false;
    }
    if (*axis < 0)
        *axis += tensor->ndim;
    return true;
}

/**
 * @brief Percentile p d'un tenseur le long d'un axe.
 *
 * @param caller Nom de la fonction appelante pour les messages d'erreur, ou
 * NULL (le nom est alors stats_percentile).
 * @param tensor Tenseur source, non vide.
 * @param p Percentile, de 0 à 100.
 * @param axis Axe réduit, négatif depuis la fin.
 * @param keepdim true pour garder l'axe avec une taille de 1.
 * @param method Méthode d'interpolation (voir interp_t).
 * @return Un nouveau tenseur, ou NULL en cas d'échec.
 * @note Rang h = (n − 1) p / 100 sur la ligne triée. Les valeurs sont lues en
 * double : un int64 au-delà de 2^53 perd de la précision.
 * @note Un NaN se range après tous les nombres.
 * @note linear et midpoint rendent un flottant, les autres méthodes gardent le
 * dtype de la source.
 */
tensor_t *stats_percentile(const char *caller, const tensor_t *tensor, double p, int axis, bool keepdim, interp_t method)
{
    tensor_t *perc;
    uint64_t low;
    uint64_t high;
    uint64_t mid;
    double interp;
    uint64_t shape[MAX_NDIM] = {0};
    dtype_t dtype;
    int n = 0;
    double index;
    size_t nb_rows;
    double *buffer;
    size_t base;
    size_t len;
    size_t esize;
    const char *data;
    double value;

    if (!caller)
        caller = "stats_percentile";
    if (!check_percentile(caller, tensor, p, method, &axis))
        return NULL;
    index = (double)(tensor->shape[axis] - 1) * p / 100.0;
    for (int i = 0; i < tensor->ndim; i++){
        if (!keepdim && i == axis)
            continue;
        shape[n++] = (keepdim && i == axis) ? 1 : tensor->shape[i];
    }
    dtype = perc_dtype(tensor->dtype, method);
    perc = tensor_new(n, shape, dtype);
    if (!perc)
        return NULL;
    len = tensor->shape[axis];
    buffer = malloc(len * sizeof(double));
    if (!buffer){
        set_error("%s: buffer memory allocation failed", caller);
        tensor_release(perc);
        return NULL;
    }
    low = (uint64_t)index;
    high = low + (index > (double)low);
    mid = (uint64_t)(index + 0.5);
    interp = index - (double)low;
    nb_rows = tensor_numel(perc);
    esize = dtype_size(tensor->dtype);
    data = storage_const_data(tensor->storage);
    for (size_t r = 0; r < nb_rows; r++){
        size_t rest = r;

        base = tensor->offset;
        for (int8_t d = tensor->ndim - 1; d >= 0; d--){
            if (d == axis)
                continue;
            base += (rest % tensor->shape[d]) * tensor->strides[d];
            rest /= tensor->shape[d];
        }
        for (size_t k = 0; k < len; k++)
            buffer[k] = READ_AS(double, data + (base + k * tensor->strides[axis]) * esize, tensor->dtype);
        qsort(buffer, len, sizeof(double), stats_cmp_f64);
        if (method == INTERP_LOWER)
            value = buffer[low];
        else if (method == INTERP_HIGHER)
            value = buffer[high];
        else if (method == INTERP_NEAREST)
            value = buffer[mid];
        else if (method == INTERP_MIDPOINT)
            value = (buffer[low] + buffer[high]) / 2.0;
        else
            value = buffer[low] + (buffer[high] - buffer[low]) * interp;
        tensor_store_value((char *)storage_data(perc->storage) + r * dtype_size(dtype), dtype, (int64_t)value, value);
    }
    free(buffer);
    return perc;
}
