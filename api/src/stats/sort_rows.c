/**
 * @file
 * @brief Met un axe en dernière dimension pour parcourir ses lignes, et le remet.
 */
#include "main.h"

/**
 * @brief Rend une copie contiguë où l'axe voulu est la dernière dimension.
 *
 * @param tensor Tenseur source.
 * @param axis Axe positif.
 * @return La copie, ou NULL en cas d'échec. Chaque ligne de l'axe est alors
 * contiguë, dans l'ordre des autres dimensions.
 */
tensor_t *stats_axis_last(const tensor_t *tensor, int axis)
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
 * @brief Remet en place l'axe que stats_axis_last avait mis en dernier.
 *
 * @param last Tenseur dont la dernière dimension est l'axe.
 * @param axis Axe positif d'origine.
 * @return Une copie contiguë dans l'ordre d'origine, ou NULL en cas d'échec.
 */
tensor_t *stats_axis_back(const tensor_t *last, int axis)
{
    uint8_t dims[MAX_NDIM] = {0};
    tensor_t *moved;
    tensor_t *back = NULL;

    for (int d = 0; d < last->ndim; d++)
        dims[d] = d < axis ? d : (d == axis ? last->ndim - 1 : d - 1);
    moved = tensor_permute(last, dims);
    if (moved)
        back = tensor_contiguous(moved);
    tensor_release(moved);
    return back;
}
