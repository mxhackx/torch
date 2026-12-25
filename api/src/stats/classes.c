/**
 * @file
 * @brief Centres des classes d'une distribution à partir de leurs bornes.
 */
#include "main.h"

/**
 * @brief Centres des classes, (e_i + e_(i+1)) / 2.
 *
 * @param edges Bornes des classes, tenseur 1D d'au moins 2 éléments.
 * @return Un tenseur float64 de n − 1 centres, ou NULL en cas d'échec.
 */
tensor_t *stats_class_centers(const tensor_t *edges)
{
    tensor_t *e;
    tensor_t *e1;
    tensor_t *e2;
    tensor_t *out;
    uint64_t shape[MAX_NDIM];
    double value = 2.0;

    if (!tensor_usable("stats_class_centers", edges))
        return NULL;
    if (edges->ndim != 1){
        set_error("stats_class_centers: edges must be 1D got %dD", edges->ndim);
        return NULL;
    }
    if (edges->shape[0] < 2){
        set_error("stats_class_centers: need at least 2 edges got %" PRIu64, edges->shape[0]);
        return NULL;
    }
    shape[0] = edges->shape[0] - 1;
    e1 = tensor_view(edges, edges->ndim, shape, edges->strides, edges->offset);
    e2 = e1 ? tensor_view(edges, edges->ndim, shape, edges->strides, edges->offset + 1) : NULL;
    e = e2 ? tensor_add(e1, e2) : NULL;
    tensor_release(e1);
    tensor_release(e2);
    out = e ? tensor_div_scalar(e, &value, DT_FLOAT64) : NULL;
    tensor_release(e);
    return out;
}
