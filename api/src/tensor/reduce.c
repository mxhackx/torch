/**
 * @file
 * @brief Moteur des réductions le long d'un axe.
 *
 * Deux familles de réductions :
 * - les réductions « fold » (somme, produit, moyenne) combinent tous les
 *   éléments d'une ligne avec une opération binaire (OP_ADD, OP_MUL) ;
 * - les réductions « pick » (max, min, argmax, argmin) gardent un élément
 *   de la ligne, choisi par une comparaison (CMP_GT, CMP_LT).
 *
 * Le calcul se fait dans un accumulateur int64 (entiers et bool) ou float64
 * (flottants), puis le résultat est converti dans le dtype de sortie.
 */
#include "main.h"

/** @brief Dtype de l'accumulateur : float64 pour un flottant, int64 sinon. */
#define ACC_DTYPE(d) (dtype_is_float(d) ? DT_FLOAT64 : DT_INT64)
/** @brief Vrai pour les réductions qui gardent un élément de la ligne. */
#define IS_PICK(op) ((op) == REDUCE_MAX || (op) == REDUCE_MIN \
    || (op) == REDUCE_ARGMAX || (op) == REDUCE_ARGMIN)

/**
 * @brief Combine tous les éléments d'une ligne : somme, produit ou moyenne.
 *
 * @param first Premier élément de la ligne.
 * @param step Écart en octets entre deux éléments.
 * @param count Nombre d'éléments.
 * @param tensor Tenseur source, pour le dtype.
 * @param op REDUCE_SUM, REDUCE_PROD ou REDUCE_MEAN.
 * @param out Adresse du résultat.
 * @param out_dtype Type du résultat.
 * @note Une ligne vide donne 0 (somme), 1 (produit) ou NaN (moyenne).
 */
static void fold_line(const char *first, size_t step, uint64_t count,
    const tensor_t *tensor, tensor_reduce_t op, char *out, dtype_t out_dtype)
{
    dtype_t acc_dtype = ACC_DTYPE(tensor->dtype);
    tensor_op_t bin_op = op == REDUCE_PROD ? OP_MUL : OP_ADD;
    int64_t unit = bin_op == OP_MUL ? 1 : 0;
    char acc[8];
    double mean;

    tensor_store_value(acc, acc_dtype, unit, (double)unit);
    for (uint64_t k = 0; k < count; k++)
        apply_op("tensor_reduce", acc, first + k * step, acc_dtype,
            tensor->dtype, acc_dtype, bin_op, acc, acc_dtype, OPK_BINARY);
    if (op == REDUCE_MEAN){
        mean = READ_AS(double, acc, acc_dtype) / (double)count;
        tensor_store_value(out, out_dtype, 0, mean);
        return;
    }
    tensor_store_value(out, out_dtype, READ_INT(acc, acc_dtype),
        READ_AS(double, acc, acc_dtype));
}

/**
 * @brief Garde un élément d'une ligne : maximum, minimum ou sa position.
 *
 * @param first Premier élément de la ligne.
 * @param step Écart en octets entre deux éléments.
 * @param count Nombre d'éléments (au moins 1).
 * @param tensor Tenseur source, pour le dtype.
 * @param op REDUCE_MAX, REDUCE_MIN, REDUCE_ARGMAX ou REDUCE_ARGMIN.
 * @param out Adresse du résultat.
 * @param out_dtype Type du résultat.
 * @note Un NaN gagne toujours, comme NumPy ; à égalité, le premier élément reste.
 */
static void pick_line(const char *first, size_t step, uint64_t count,
    const tensor_t *tensor, tensor_reduce_t op, char *out, dtype_t out_dtype)
{
    dtype_t acc_dtype = ACC_DTYPE(tensor->dtype);
    tensor_op_t cmp = (op == REDUCE_MAX || op == REDUCE_ARGMAX) ? CMP_GT : CMP_LT;
    char best[8];
    uint64_t where = 0;

    for (uint64_t k = 0; k < count; k++){
        const char *cur = first + k * step;
        double value = READ_AS(double, cur, tensor->dtype);
        double kept = k ? READ_AS(double, best, acc_dtype) : 0;
        uint8_t better = 0;

        if (k)
            apply_op("tensor_reduce", cur, best, tensor->dtype, acc_dtype,
                acc_dtype, cmp, &better, DT_BOOL, OPK_CMP);
        if (k && !(kept == kept && (value != value || better)))
            continue;
        tensor_store_value(best, acc_dtype, READ_INT(cur, tensor->dtype), value);
        where = k;
    }
    if (op == REDUCE_ARGMAX || op == REDUCE_ARGMIN)
        tensor_store_value(out, out_dtype, (int64_t)where, 0);
    else
        tensor_store_value(out, out_dtype, READ_INT(best, acc_dtype),
            READ_AS(double, best, acc_dtype));
}

/**
 * @brief Choisit le dtype du résultat d'une réduction.
 *
 * @param dtype Type de l'entrée.
 * @param op Réduction.
 * @return int64 pour les positions, et pour les sommes et produits d'entiers ;
 * sinon le type d'entrée.
 */
static dtype_t reduce_dtype(dtype_t dtype, tensor_reduce_t op)
{
    if (op == REDUCE_ARGMAX || op == REDUCE_ARGMIN)
        return DT_INT64;
    if ((op == REDUCE_SUM || op == REDUCE_PROD) && !dtype_is_float(dtype))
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
    if (!tensor_is_valid(caller, tensor))
        return false;
    if ((int)op < 0 || op >= REDUCE_COUNT){
        set_error("%s: invalid reduction %d", caller, (int)op);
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
    if (IS_PICK(op) && !tensor->shape[*axis]){
        set_error("%s: axis %d is empty", caller, *axis);
        return false;
    }
    return true;
}

/**
 * @brief Donne le premier élément de la ligne courante, puis passe à la suivante.
 *
 * @param tensor Tenseur source.
 * @param axis Axe réduit, positif.
 * @param indices Indices de la ligne courante, un par dimension, avec 0 sur
 * l'axe réduit. Avancés sur place à la ligne suivante, avec retenue.
 * @return L'adresse du premier élément de la ligne courante, ou NULL s'il n'y a
 * pas de données.
 * @note Les lignes sont parcourues dans l'ordre du résultat.
 */
static const char *line_start(const tensor_t *tensor, int axis, uint64_t indices[MAX_NDIM])
{
    const char *first = storage_const_data(tensor->storage);

    first = first ? first + tensor_byte_offset(tensor, indices) : NULL;
    for (int d = tensor->ndim - 1; d >= 0; d--){
        if (d == axis)
            continue;
        if (++indices[d] != tensor->shape[d])
            break;
        indices[d] = 0;
    }
    return first;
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
    uint8_t ndim = 0;
    tensor_t *out;
    size_t step;
    uint64_t indices[MAX_NDIM] = {0};

    if (!check_reduce(caller, tensor, &axis, op))
        return NULL;
    for (int d = 0; d < tensor->ndim; d++)
        if (d != axis || keepdim)
            shape[ndim++] = d == axis ? 1 : tensor->shape[d];
    out = tensor_new(ndim, shape, ndim, reduce_dtype(tensor->dtype, op));
    if (!out)
        return NULL;
    step = tensor->strides[axis] * dtype_size(tensor->dtype);
    for (size_t n = 0; n < tensor_numel(out); n++){
        const char *first = line_start(tensor, axis, indices);
        char *dst = (char *)storage_data(out->storage) + n * dtype_size(out->dtype);

        if (IS_PICK(op))
            pick_line(first, step, tensor->shape[axis], tensor, op, dst, out->dtype);
        else
            fold_line(first, step, tensor->shape[axis], tensor, op, dst, out->dtype);
    }
    return out;
}
