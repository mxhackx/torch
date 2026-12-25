/**
 * @file
 * @brief Moteur des réductions le long d'un axe.
 *
 * Trois familles de réductions :
 * - les réductions « fold » (somme, produit, moyenne) combinent tous les
 *   éléments d'une ligne avec une opération binaire (OP_ADD, OP_MUL) ;
 * - les réductions « pick » (max, min, argmax, argmin) gardent un élément
 *   de la ligne, choisi par une comparaison (CMP_GT, CMP_LT) ;
 * - les réductions « truth » (any, all) testent si les éléments sont non nuls.
 *
 * Le calcul se fait dans un accumulateur int64 (entiers et bool) ou float64
 * (flottants), puis le résultat est converti dans le dtype de sortie.
 */
#include "main.h"

/** @brief Dtype de l'accumulateur : float64 pour un flottant, int64 sinon. */
#define ACC_DTYPE(d) (dtype_is_float(d) ? DT_FLOAT64 : DT_INT64)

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
 * @brief Teste les éléments d'une ligne : au moins un non nul, ou tous non nuls.
 *
 * @param first Premier élément de la ligne.
 * @param step Écart en octets entre deux éléments.
 * @param count Nombre d'éléments.
 * @param tensor Tenseur source, pour le dtype.
 * @param op REDUCE_ANY ou REDUCE_ALL.
 * @param out Adresse du résultat.
 * @param out_dtype Type du résultat.
 * @note Une ligne vide donne faux (any) ou vrai (all). Un NaN compte comme non nul.
 */
static void truth_line(const char *first, size_t step, uint64_t count,
    const tensor_t *tensor, tensor_reduce_t op, char *out, dtype_t out_dtype)
{
    bool wanted = op == REDUCE_ANY;
    bool result = !wanted;

    for (uint64_t k = 0; k < count; k++){
        bool nonzero = READ_AS(double, first + k * step, tensor->dtype) != 0;

        if (nonzero == wanted){
            result = wanted;
            break;
        }
    }
    tensor_store_value(out, out_dtype, result, result);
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
 * @brief Compte, sur une ligne, les éléments qui vérifient la comparaison avec value.
 *
 * @param first Premier élément de la ligne.
 * @param step Pas entre deux éléments, en octets.
 * @param count Nombre d'éléments.
 * @param tensor Tenseur source (dtype de lecture).
 * @param op REDUCE_EQUAL, NE, GREATER ou LESS.
 * @param out Destination de l'effectif.
 * @param out_dtype Dtype de la destination.
 * @param value Valeur comparée.
 */
static void cmp_line(const char *first, size_t step, uint64_t count,
    const tensor_t *tensor, tensor_reduce_t op, char *out, dtype_t out_dtype, double value)
{
    int64_t total = 0;
    double elmt;

    for (uint64_t k = 0; k < count; k++){
        elmt = READ_AS(double, first + k * step, tensor->dtype);

        switch (op){
            case REDUCE_EQUAL:
                total += elmt == value ? 1 : 0;
                break;
            case REDUCE_GREATER:
                total += elmt > value ? 1 : 0;
                break;
            case REDUCE_LESS:
                total += elmt < value ? 1 : 0;
                break;
            case REDUCE_NE:
                total += elmt != value ? 1 : 0;
                break;
            default:
                break;
        }
    }
    tensor_store_value(out, out_dtype, total, total);
}

/**
 * @brief Réduit un tenseur le long d'un axe.
 *
 * @param caller Nom de la fonction publique.
 * @param tensor Tenseur source.
 * @param axis Axe réduit, négatif depuis la fin.
 * @param keepdim true pour garder l'axe avec une taille de 1.
 * @param op Réduction.
 * @param value Valeur comparée, lue seulement pour REDUCE_EQUAL, NE, GREATER et LESS.
 * @return Un nouveau tenseur contigu, ou NULL en cas d'échec.
 */
tensor_t *tensor_reduce(const char *caller, const tensor_t *tensor, int axis,
    bool keepdim, tensor_reduce_t op, double value)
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
    out = tensor_new(ndim, shape, reduce_dtype(tensor->dtype, op));
    if (!out)
        return NULL;
    step = tensor->strides[axis] * dtype_size(tensor->dtype);
    for (size_t n = 0; n < tensor_numel(out); n++){
        const char *first = line_start(tensor, axis, indices);
        char *dst = (char *)storage_data(out->storage) + n * dtype_size(out->dtype);

        if (IS_PICK(op))
            pick_line(first, step, tensor->shape[axis], tensor, op, dst, out->dtype);
        else if (IS_TRUTH(op))
            truth_line(first, step, tensor->shape[axis], tensor, op, dst, out->dtype);
        else if (IS_CMP(op))
            cmp_line(first, step, tensor->shape[axis], tensor, op, dst, out->dtype, value);
        else
            fold_line(first, step, tensor->shape[axis], tensor, op, dst, out->dtype);
    }
    return out;
}
