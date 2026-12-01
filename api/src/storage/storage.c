#include "main.h"
#include "include/struct.h"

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
