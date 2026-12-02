/**
 * @file
 * @brief Prototypes du module storage.
 */
#ifndef STORAGE_PROTO_H
    #define STORAGE_PROTO_H
/** @brief Storage opaque hors du module. */
typedef struct storage storage_t;
storage_t *storage_new(size_t nbytes);

void storage_retain(storage_t *storage);
void storage_free(storage_t *storage);
void storage_release(storage_t *storage);

int storage_zero(storage_t *storage);
int storage_fill(storage_t *storage, unsigned char val);

void *storage_data(storage_t *storage);
const void *storage_const_data(storage_t *storage);
size_t storage_nbytes(const storage_t *storage);
size_t storage_refcount(const storage_t *storage);

bool storage_is_allocated(const storage_t *storage);
bool storage_is_empty(const storage_t *storage);

int storage_copy_from(storage_t *storage, const void *src, size_t nbytes);
int storage_copy_to(const storage_t *storage, void *dst, size_t nbytes);
int storage_copy(storage_t *dst, const storage_t *src);

storage_t *storage_clone(const storage_t *storage);

int storage_swap(storage_t *a, storage_t *b);
int storage_resize(storage_t *storage, size_t new_nbytes);
int storage_set(storage_t *storage, const void *val, size_t offset,
    size_t itemsize);
int storage_fill_value(storage_t *storage, const void *val, size_t offset,
    size_t itemsize);

#endif
