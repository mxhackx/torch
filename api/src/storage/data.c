#include "main.h"
#include "include/struct.h"

void *storage_data(storage_t *storage)
{
    if (!storage){
        set_error("storage_data: storage is NULL");
        return NULL;
    }
    return storage->data;
}

const void *storage_const_data(storage_t *storage)
{
    if (!storage){
        set_error("storage_const_data: storage is NULL");
        return NULL;
    }
    return storage->data;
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
