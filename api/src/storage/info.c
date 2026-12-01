#include "main.h"
#include "include/struct.h"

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
