/**
 * @file
 * @brief Copies d'octets entre storages et tampons, clonage.
 */
#include "main.h"
#include "include/struct.h"

/**
 * @brief Copie un tampon vers le début du storage.
 *
 * @param storage Destination.
 * @param src Tampon source.
 * @param nbytes Nombre d'octets.
 * @return 0 en cas de succès, -1 sinon.
 */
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

/**
 * @brief Copie le début du storage vers un tampon.
 *
 * @param storage Source.
 * @param dst Tampon de destination.
 * @param nbytes Nombre d'octets.
 * @return 0 en cas de succès, -1 sinon.
 */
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

/**
 * @brief Copie un storage dans un autre de même taille.
 *
 * @param dst Destination.
 * @param src Source.
 * @return 0 en cas de succès, -1 sinon.
 */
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

/**
 * @brief Crée une copie indépendante.
 *
 * @param storage Storage à copier.
 * @return La copie, ou NULL en cas d'échec.
 */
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
