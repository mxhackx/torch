#include "main.h"

void *free_and_return_null(void *data)
{
    free(data);
    return NULL;
}

static int check_args(uint8_t ndim, const uint64_t *shape, size_t shape_len,
    dtype_t dtype)
{
    if (ndim > MAX_NDIM || ndim != shape_len || (ndim > 0 && !shape)){
        set_error("tensor_new: invalid ndim or shape (ndim %u, "
            "shape_len %zu, max %d)", ndim, shape_len, MAX_NDIM);
        return (-1);
    }
    if ((unsigned int)dtype >= DT_COUNT){
        set_error("tensor_new: invalid dtype %d", (int)dtype);
        return (-1);
    }
    return (0);
}

static int fill_layout(tensor_t *tensor, const uint64_t *shape, uint8_t ndim,
    size_t *nbytes)
{
    uint64_t numel = 1;
    uint64_t dim = 0;
    bool empty = false;

    for (int i = ndim - 1; i >= 0; i--){
        dim = shape[i] == 0 ? 1 : shape[i];
        empty = empty || shape[i] == 0;
        tensor->shape[i] = shape[i];
        if (numel > UINT64_MAX / dim)
            return (-1);
        tensor->strides[i] = (int64_t)numel;
        numel *= dim;
    }
    if (numel > SIZE_MAX / *nbytes)
        return (-1);
    *nbytes = empty ? 0 : *nbytes * numel;
    return (0);
}

tensor_t *tensor_new(uint8_t ndim, const uint64_t *shape, size_t shape_len,
    dtype_t dtype)
{
    tensor_t *tensor = NULL;
    size_t nbytes;

    if (check_args(ndim, shape, shape_len, dtype) == -1)
        return NULL;
    nbytes = dtype_size(dtype);
    tensor = calloc(1, sizeof(*tensor));
    if (!tensor){
        set_error("tensor_new: tensor allocation failed");
        return NULL;
    }
    if (fill_layout(tensor, shape, ndim, &nbytes) == -1){
        set_error("tensor_new: shape too large, size overflows");
        return free_and_return_null(tensor);
    }
    tensor->ndim = ndim;
    tensor->dtype = dtype;
    tensor->storage = storage_new(nbytes);
    if (!tensor->storage){
        set_error("tensor_new: cannot allocate %zu bytes", nbytes);
        return free_and_return_null(tensor);
    } 
    return tensor;
}

void tensor_release(tensor_t *tensor)
{
    if (!tensor)
        return;
    storage_release(tensor->storage);
    free(tensor);
}
/*To recheck*/
static bool check_tensor_layout(const tensor_t *tensor)
{
    uint64_t min_index = tensor->offset;
    uint64_t max_index = tensor->offset;
    uint64_t displacement = 0;
    uint64_t dim = 0;
    size_t itemsize = dtype_size(tensor->dtype);
    size_t nbytes = storage_nbytes(tensor->storage);
    bool empty = false;

    for (uint8_t i = 0; i < tensor->ndim; i++){
        dim = tensor->shape[i];

        if (dim == 0){
            empty = true;
            continue;
        }
        if (tensor->strides[i] == 0)
            continue;
        if (dim - 1 > INT64_MAX){
            set_error("tensor_is_valid: dim %u is too large", i);
            return false;
        }
        if (tensor->strides[i] > 0){
            if ((uint64_t)tensor->strides[i] >
                UINT64_MAX / (dim - 1)){
                set_error("tensor_is_valid: layout overflows at dim %u", i);
                return false;
            }
            displacement = (dim - 1) * tensor->strides[i];
            if (max_index > UINT64_MAX - displacement){
                set_error("tensor_is_valid: layout overflows at dim %u", i);
                return false;
            }
            max_index += displacement;
        } else {
            uint64_t abs_stride =
                (uint64_t)(-(tensor->strides[i] + 1)) + 1;

            if (abs_stride > UINT64_MAX / (dim - 1)){
                set_error("tensor_is_valid: layout overflows at dim %u", i);
                return false;
            }
            displacement = (dim - 1) * abs_stride;
            if (min_index < displacement){
                set_error("tensor_is_valid: dim %u reaches before the storage",
                    i);
                return false;
            }
            min_index -= displacement;
        }
    }
    if (empty){
        if (nbytes != 0)
            set_error("tensor_is_valid: empty tensor with %zu bytes",
                nbytes);
        return nbytes == 0;
    }
    if (itemsize == 0 || max_index == UINT64_MAX){
        set_error("tensor_is_valid: last element index overflows");
        return false;
    }
    if (max_index + 1 > SIZE_MAX / itemsize){
        set_error("tensor_is_valid: size in bytes overflows");
        return false;
    }
    if ((size_t)(max_index + 1) * itemsize > nbytes){
        set_error("tensor_is_valid: layout exceeds the storage "
            "(%zu bytes)", nbytes);
        return false;
    }
    return true;
}

bool tensor_is_valid(const tensor_t *tensor)
{
    void *data;
    size_t nbytes;

    if (!tensor){
        set_error("tensor_is_valid: tensor is NULL");
        return false;
    }
    if (tensor->ndim > MAX_NDIM){
        set_error("tensor_is_valid: ndim %u is greater than %d",
            tensor->ndim, MAX_NDIM);
        return false;
    }
    if (!dtype_is_valid(tensor->dtype)){
        set_error("tensor_is_valid: invalid dtype %d", (int)tensor->dtype);
        return false;
    }
    if (!tensor->storage || storage_refcount(tensor->storage) == 0){
        set_error("tensor_is_valid: storage is missing or released");
        return false;
    }
    data = storage_data(tensor->storage);
    nbytes = storage_nbytes(tensor->storage);
    if (data == NULL && nbytes != 0){
        set_error("tensor_is_valid: storage has a size but no data");
        return false;
    }
    if (data != NULL && nbytes == 0){
        set_error("tensor_is_valid: storage has data but no size");
        return false;
    }
    return check_tensor_layout(tensor);
}

size_t tensor_numel(const tensor_t *tensor)
{
    size_t numel = 1;

    if (!tensor){
        set_error("tensor_numel: tensor is NULL");
        return (0);
    }
    if (tensor->ndim > MAX_NDIM){
        set_error("tensor_numel: ndim %u is greater than %d",
            tensor->ndim, MAX_NDIM);
        return (0);
    }
    for (uint8_t i = 0; i < tensor->ndim; i++){
        if (tensor->shape[i] == 0)
            return (0);
        if (tensor->shape[i] > SIZE_MAX / numel){
            set_error("tensor_numel: numel overflow");
            return (0);
        }
        numel *= tensor->shape[i];
    }
    return numel;
}

const uint64_t *tensor_shape(const tensor_t *tensor)
{
    if (!tensor){
        set_error("tensor_shape: tensor is NULL");
        return NULL;
    }
    return tensor->shape;
}

bool tensor_is_empty(const tensor_t * tensor)
{
    void *data;

    if (!tensor){
        set_error("tensor_is_empty: tensor is NULL");
        return false;
    }
    if (tensor->ndim > MAX_NDIM){
        set_error("tensor_is_empty: ndim %u is greater than %d",
            tensor->ndim, MAX_NDIM);
        return false;
    }
    for (int i = 0; i < tensor->ndim; i++){
        if (tensor->shape[i] == 0)
            return true;
    }
    return false;
}

bool tensor_get(const tensor_t *tensor, const int64_t *indices, size_t indices_len, void *out)
{
    void *data;
    uint64_t index;
    uint64_t displacement;
    size_t dsize;
    size_t offset;

    if (!out){
        set_error("tensor_get: out is NULL");
        return false;
    }
    if (!tensor_is_valid(tensor))
        return false;
    if (tensor_is_empty(tensor)){
        set_error("tensor_get: tensor is empty");
        return false;
    }
    if (!indices && tensor->ndim != 0){
        set_error("tensor_get: indices is NULL");
        return false;
    }
    if (indices_len != tensor->ndim || indices_len > MAX_NDIM){
        set_error("tensor_get: %zu indices given, tensor has %u dims",
            indices_len, tensor->ndim);
        return false;
    }
    data = storage_data(tensor->storage);
    if (!data){
        set_error("tensor_get: storage has no data");
        return false;
    }
    index = tensor->offset;
    for (int i = 0; i < indices_len; i++){
        int64_t indice = indices[i] < 0 ? indices[i] + (int64_t)tensor->shape[i] : indices[i];
        if (indice >= tensor->shape[i] || indice < 0){
            set_error("tensor_get: index %lld out of range for dim %d "
                "of size %llu", (long long)indices[i], i,
                (unsigned long long)tensor->shape[i]);
            return false;
        }
        if (__builtin_mul_overflow(indice, tensor->strides[i], &displacement)){
            set_error("tensor_get: position overflows at dim %d", i);
            return false;
        }
        if (__builtin_add_overflow(index, displacement, &index)){
            set_error("tensor_get: position overflows at dim %d", i);
            return false;
        }
    }
    dsize = dtype_size(tensor->dtype);
    if (index > SIZE_MAX / dsize){
        set_error("tensor_get: byte offset overflows");
        return false;
    }
    offset = dsize * index;
    if (offset > storage_nbytes(tensor->storage) - dsize){
        set_error("tensor_get: element is outside the storage");
        return false;
    }
    memcpy(out, (char *)data + offset, dsize);
    return true;
}
