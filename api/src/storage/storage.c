#include "main.h"

typedef struct storage {
    void *data;
    size_t nbytes;
    size_t refcount;
} storage_t;

storage_t *storage_new(size_t nbytes)
{
    storage_t *storage = malloc(sizeof(storage_t));

    if (!storage){
        set_error("storage_new: out of memory");
        return NULL;
    }
    storage->nbytes = nbytes;
    storage->data = NULL;
    if (nbytes > 0){
        storage->data = malloc(nbytes);
        if (!storage->data){
            free(storage);
            set_error("storage_new: cannot allocate %zu bytes", nbytes);
            return NULL;
        }
    }
    storage->refcount = 1;
    return storage;
}

void storage_retain(storage_t *storage)
{
    if (!storage || storage->refcount == SIZE_MAX)
        return;
    storage->refcount++;
}

void storage_free(storage_t *storage)
{
    if (!storage)
        return;
    free(storage->data);
    free(storage);
}

void storage_release(storage_t *storage)
{
    if (!storage)
        return;
    if (storage->refcount == 0){
        set_error("storage_release: storage already released");
        return;
    }
    storage->refcount--;
    if (storage->refcount == 0)
        storage_free(storage);
}

int storage_zero(storage_t *storage)
{
    if (!storage){
        set_error("storage_zero: storage is NULL");
        return (-1);
    }
    if (storage->nbytes == 0)
        return (0);
    if (!storage->data){
        set_error("storage_zero: storage has no data");
        return (-1);
    }
    memset(storage->data, 0, storage->nbytes);
    return (0);
}

int storage_fill(storage_t *storage, unsigned char val)
{
    if (!storage){
        set_error("storage_fill: storage is NULL");
        return (-1);
    }
    if (storage->nbytes == 0)
        return (0);
    if (!storage->data){
        set_error("storage_fill: storage has no data");
        return (-1);
    }
    memset(storage->data, val, storage->nbytes);
    return (0);
}

const void *storage_const_data(storage_t *storage)
{
    if (!storage){
        set_error("storage_const_data: storage is NULL");
        return NULL;
    }
    return storage->data;
}

void *storage_data(storage_t *storage)
{
    if (!storage){
        set_error("storage_data: storage is NULL");
        return NULL;
    }
    return storage->data;
}

size_t storage_nbytes(const storage_t *storage)
{
    if (!storage){
        set_error("storage_nbytes: storage is NULL");
        return (0);
    }
    return storage->nbytes;
}

size_t storage_refcount(const storage_t *storage)
{
    if (!storage){
        set_error("storage_refcount: storage is NULL");
        return (0);
    }
    return storage->refcount;
}

bool storage_is_allocated(const storage_t *storage)
{
    return !(storage == NULL || storage->nbytes == 0 || storage->data == NULL);
}

bool storage_is_empty(const storage_t *storage)
{
    if (!storage)
        return true;
    return storage->nbytes == 0;
}

int storage_copy_from(storage_t *storage, const void *src, size_t nbytes)
{
    if (!storage){
        set_error("storage_copy_from: storage is NULL");
        return (-1);
    }
    if (nbytes > storage->nbytes){
        set_error("storage_copy_from: %zu bytes requested, storage holds %zu",
            nbytes, storage->nbytes);
        return (-1);
    }
    if (!src && nbytes > 0){
        set_error("storage_copy_from: src is NULL");
        return (-1);
    }
    if (nbytes == 0)
        return (0);
    if (!storage->data){
        set_error("storage_copy_from: storage has no data");
        return (-1);
    }
    memcpy(storage->data, src, nbytes);
    return (0);
}

int storage_copy_to(const storage_t *storage, void *dst, size_t nbytes)
{
    if (!storage){
        set_error("storage_copy_to: storage is NULL");
        return (-1);
    }
    if (nbytes > storage->nbytes){
        set_error("storage_copy_to: %zu bytes requested, storage holds %zu",
            nbytes, storage->nbytes);
        return (-1);
    }
    if (!dst && nbytes > 0){
        set_error("storage_copy_to: dst is NULL");
        return (-1);
    }
    if (nbytes == 0)
        return (0);
    if (!storage->data){
        set_error("storage_copy_to: storage has no data");
        return (-1);
    }
    memcpy(dst, storage->data, nbytes);
    return (0);
}

int storage_copy(storage_t *dst, const storage_t *src)
{
    if (!dst || !src){
        set_error("storage_copy: storage is NULL");
        return (-1);
    }
    if (dst == src)
        return (0);
    if (dst->nbytes != src->nbytes){
        set_error("storage_copy: size mismatch (%zu and %zu bytes)",
            dst->nbytes, src->nbytes);
        return (-1);
    }
    if (dst->nbytes == 0)
        return (0);
    if (!dst->data || !src->data){
        set_error("storage_copy: storage has no data");
        return (-1);
    }
    memcpy(dst->data, src->data, src->nbytes);
    return (0);
}

storage_t *storage_clone(const storage_t *storage)
{
    if (!storage){
        set_error("storage_clone: storage is NULL");
        return NULL;
    }
    storage_t *clone = storage_new(storage->nbytes);

    if (!clone)
        return NULL;
    if (storage_copy(clone, storage) == -1){
        storage_release(clone);
        return NULL;
    }
    return clone;
}

int storage_swap(storage_t *a, storage_t *b)
{
    void *c;
    size_t s;

    if (!a || !b){
        set_error("storage_swap: storage is NULL");
        return (-1);
    }
    if (a == b)
        return (0);
    s = a->nbytes;
    a->nbytes = b->nbytes;
    b->nbytes = s;
    c = a->data;
    a->data = b->data;
    b->data = c;
    return (0);
}

int storage_resize(storage_t *storage, size_t new_nbytes)
{
    void *data = NULL;

    if (!storage){
        set_error("storage_resize: storage is NULL");
        return (-1);
    }
    if (storage->refcount != 1){
        set_error("storage_resize: storage is shared (refcount %zu)",
            storage->refcount);
        return (-1);
    }
    if (new_nbytes == storage->nbytes)
        return (0);
    if ((storage->nbytes > 0 && storage->data == NULL)
        || (storage->nbytes == 0 && storage->data != NULL)){
        set_error("storage_resize: data and size are inconsistent");
        return (-1);
    }
    if (new_nbytes == 0){
        free(storage->data);
        storage->data = NULL;
        storage->nbytes = 0;
        return (0);
    }
    data = realloc(storage->data, new_nbytes);
    if (data == NULL){
        set_error("storage_resize: cannot allocate %zu bytes", new_nbytes);
        return (-1);
    }
    storage->nbytes = new_nbytes;
    storage->data = data;
    return (0);
}
