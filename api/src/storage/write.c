/**
 * @file
 * @brief Écriture d'un élément et remplissage par motif dans un storage.
 */
#include "main.h"
#include "include/struct.h"

/**
 * @brief Écrit un élément à une position du storage.
 *
 * @param storage Storage concerné.
 * @param val Octets à copier.
 * @param offset Position de départ, en octets.
 * @param itemsize Nombre d'octets à copier.
 * @return 0 en cas de succès, -1 sinon.
 */
int storage_set(storage_t *storage, const void *val, size_t offset,
    size_t itemsize)
{
    if (!storage){
        set_error("storage_set: storage is NULL");
        return (-1);
    }
    if (itemsize > storage->nbytes || offset > storage->nbytes - itemsize){
        set_error("storage_set: %zu bytes at offset %zu do not fit, "
            "storage holds %zu", itemsize, offset, storage->nbytes);
        return (-1);
    }
    if (itemsize == 0)
        return (0);
    if (!storage->data){
        set_error("storage_set: storage has no data");
        return (-1);
    }
    if (!val){
        set_error("storage_set: value must be non-null");
        return (-1);
    }
    memcpy((char *)storage->data + offset, val, itemsize);
    return (0);
}

/**
 * @brief Remplit le storage, à partir d'une position, en répétant un motif.
 *
 * @param storage Storage concerné.
 * @param val Motif à répéter.
 * @param offset Position de départ, en octets.
 * @param itemsize Taille du motif, en octets.
 * @return 0 en cas de succès, -1 sinon.
 * @note Un storage vide est accepté : il n'y a rien à remplir.
 */
int storage_fill_value(storage_t *storage, const void *val, size_t offset,
    size_t itemsize)
{
    size_t filled;
    size_t remaining;
    char *data;

    if (!storage){
        set_error("storage_fill_value: storage is NULL");
        return -1;
    }
    if (storage->nbytes == 0)
        return 0;
    if (itemsize == 0 || itemsize > storage->nbytes
        || offset > storage->nbytes - itemsize){
        set_error("storage_fill_value: %zu bytes at offset %zu do not fit, "
            "storage holds %zu", itemsize, offset, storage->nbytes);
        return -1;
    }
    if (!storage->data){
        set_error("storage_fill_value: storage has no data");
        return -1;
    }
    if (!val){
        set_error("storage_fill_value: value must be non-null");
        return -1;
    }
    data = (char *)storage->data + offset;
    remaining = storage->nbytes - offset;
    memcpy(data, val, itemsize);
    filled = itemsize;

    while (filled < remaining){
        size_t count = filled;

        if (count > remaining - filled)
            count = remaining - filled;

        memcpy(data + filled, data, count);
        filled += count;
    }
    return 0;
}
