/**
 * @file
 * @brief Moteur des réductions le long d'un axe.
 */
#include "main.h"

/**
 * @brief Réduit une ligne d'éléments en une somme, une moyenne ou un extremum.
 *
 * @param first Premier élément de la ligne.
 * @param step Écart en octets entre deux éléments.
 * @param count Nombre d'éléments.
 * @param tensor Tenseur source, pour le dtype.
 * @param op Réduction.
 * @param out Adresse du résultat.
 * @param out_dtype Type du résultat.
 */
static void reduce_line(const char *first, size_t step, uint64_t count,
    const tensor_t *tensor, tensor_reduce_t op, char *out, dtype_t out_dtype)
{
    bool max = op == REDUCE_MAX || op == REDUCE_ARGMAX;
    bool pick = max || op == REDUCE_MIN || op == REDUCE_ARGMIN;
    int64_t best_i = 0;
    double best_f = 0;
    uint64_t where = 0;
    int64_t i;
    double f;

    for (uint64_t k = 0; k < count; k++){
        tensor_load_value(first + k * step, tensor->dtype, &i, &f);
        if (!pick){
            best_i = (int64_t)((uint64_t)best_i + (uint64_t)i);
            best_f += f;
            continue;
        }
        if (k && (dtype_is_float(tensor->dtype)
            ? best_f != best_f || !(f != f || (max ? f > best_f : f < best_f))
            : !(max ? i > best_i : i < best_i)))
            continue;
        best_i = i;
        best_f = f;
        where = k;
    }
    if (op == REDUCE_MEAN)
        best_f /= (double)count;
    if (op == REDUCE_ARGMAX || op == REDUCE_ARGMIN)
        best_i = (int64_t)where;
    tensor_store_value(out, out_dtype, best_i, best_f);
}

/**
 * @brief Choisit le dtype du résultat d'une réduction.
 *
 * @param dtype Type de l'entrée.
 * @param op Réduction.
 * @return int64 pour les positions et les sommes entières, sinon le type d'entrée.
 */
static dtype_t reduce_dtype(dtype_t dtype, tensor_reduce_t op)
{
    if (op == REDUCE_ARGMAX || op == REDUCE_ARGMIN)
        return DT_INT64;
    if (op == REDUCE_SUM && !dtype_is_float(dtype))
        return DT_INT64;
    return dtype;
}

/**
 * @brief Vérifie les arguments et normalise l'axe.
 *
 * @param caller Nom de la fonction publique.
 * @param tensor Tenseur.
 * @param axis Axe, négatif depuis la fin ; reçoit l'axe positif.
 * @param op Réduction.
 * @return true si la réduction est possible.
 */
static bool check_reduce(const char *caller, const tensor_t *tensor, int *axis,
    tensor_reduce_t op)
{
    if (!tensor_is_valid(tensor)){
        set_error("%s: tensor is not valid", caller);
        return false;
    }
    if (*axis < -tensor->ndim || *axis >= tensor->ndim){
        set_error("%s: axis %d out of range for %u dims", caller, *axis, tensor->ndim);
        return false;
    }
    if (*axis < 0)
        *axis += tensor->ndim;
    if (op == REDUCE_MEAN && !dtype_is_float(tensor->dtype)){
        set_error("%s: dtype %s is not a float, use tensor_cast first", caller,
            dtype_name(tensor->dtype));
        return false;
    }
    if (op != REDUCE_SUM && op != REDUCE_MEAN && !tensor->shape[*axis]){
        set_error("%s: axis %d is empty", caller, *axis);
        return false;
    }
    return true;
}

/**
 * @brief Réduit un tenseur le long d'un axe.
 *
 * @param caller Nom de la fonction publique.
 * @param tensor Tenseur source.
 * @param axis Axe réduit, négatif depuis la fin.
 * @param keepdim true pour garder l'axe avec une taille de 1.
 * @param op Réduction.
 * @return Un nouveau tenseur contigu, ou NULL en cas d'échec.
 */
tensor_t *tensor_reduce(const char *caller, const tensor_t *tensor, int axis,
    bool keepdim, tensor_reduce_t op)
{
    uint64_t shape[MAX_NDIM] = {0};
    uint64_t indices[MAX_NDIM] = {0};
    uint8_t ndim = 0;
    tensor_t *out;
    size_t itemsize;

    if (!check_reduce(caller, tensor, &axis, op))
        return NULL;
    for (int d = 0; d < tensor->ndim; d++)
        if (d != axis || keepdim)
            shape[ndim++] = d == axis ? 1 : tensor->shape[d];
    out = tensor_new(ndim, shape, ndim, reduce_dtype(tensor->dtype, op));
    if (!out)
        return NULL;
    itemsize = dtype_size(tensor->dtype);
    for (size_t n = 0; n < tensor_numel(out); n++){
        const char *first = storage_const_data(tensor->storage);
        size_t rest = n;

        for (int d = tensor->ndim - 1; d >= 0; d--){
            if (d == axis)
                continue;
            indices[d] = rest % tensor->shape[d];
            rest /= tensor->shape[d];
        }
        if (first)
            first += tensor_byte_offset(tensor, indices);
        reduce_line(first, tensor->strides[axis] * itemsize, tensor->shape[axis],
            tensor, op, (char *)storage_data(out->storage)
            + n * dtype_size(out->dtype), out->dtype);
    }
    return out;
}
