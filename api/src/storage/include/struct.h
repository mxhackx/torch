#ifndef STORAGE_STRUCT_H
    #define STORAGE_STRUCT_H
typedef struct storage {
    void *data;
    size_t nbytes;
    size_t refcount;
} storage_t;

#endif
