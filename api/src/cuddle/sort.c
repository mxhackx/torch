/**
 * @file
 * @brief Tri stable d'un dataframe par une colonne.
 */
#include "main.h"

/**
 * @brief Fusionne deux moitiés triées de idx (tri stable).
 * @param c La colonne de tri.
 * @param asc true pour l'ordre croissant.
 * @param idx Les indices.
 * @param tmp Tampon de même taille.
 * @param lo Début.
 * @param mid Milieu.
 * @param hi Fin (exclue).
 */
static void merge(const column_t *c, bool asc, size_t *idx, size_t *tmp, size_t lo, size_t mid,
                  size_t hi)
{
    size_t a = lo;
    size_t b = mid;
    size_t k = lo;
    bool na;
    bool nb;
    int cmp;

    while (a < mid && b < hi){
        na = column_missing(c, idx[a]);
        nb = column_missing(c, idx[b]);
        cmp = na || nb ? (na == nb ? 0 : (na ? 1 : -1)) : column_compare(c, idx[a], idx[b]);
        if (!na && !nb && !asc)
            cmp = -cmp;
        tmp[k++] = cmp <= 0 ? idx[a++] : idx[b++];
    }
    while (a < mid)
        tmp[k++] = idx[a++];
    while (b < hi)
        tmp[k++] = idx[b++];
    memcpy(idx + lo, tmp + lo, (hi - lo) * sizeof(size_t));
}

/**
 * @brief Tri fusion récursif de idx.
 * @param c La colonne de tri.
 * @param asc true pour l'ordre croissant.
 * @param idx Les indices.
 * @param tmp Tampon de même taille.
 * @param lo Début.
 * @param hi Fin (exclue).
 */
static void msort(const column_t *c, bool asc, size_t *idx, size_t *tmp, size_t lo, size_t hi)
{
    size_t mid = lo + (hi - lo) / 2;

    if (hi - lo < 2)
        return;
    msort(c, asc, idx, tmp, lo, mid);
    msort(c, asc, idx, tmp, mid, hi);
    merge(c, asc, idx, tmp, lo, mid, hi);
}

/**
 * @brief Extrait les clés d'une colonne numérique sans valeur manquante, pour le tri rapide.
 * @param c La colonne.
 * @param n Nombre de lignes.
 * @return Les clés en double (à libérer), ou NULL si la colonne est de texte, a des valeurs
 * manquantes ou NaN, ou a des entiers trop grands pour être exacts en double (plus de 2^53).
 */
static double *extract_keys(const column_t *c, size_t n)
{
    double *keys = c->type == COL_STRING || c->valid ? NULL : malloc((n + 1) * sizeof(double));
    int64_t big = (int64_t)1 << 53;

    for (size_t r = 0; keys && r < n; r++){
        keys[r] = column_number(c, r);
        if (isnan(keys[r]) || (!column_is_float(c) && (column_int(c, r) > big || column_int(c, r) < -big))){
            free(keys);
            return NULL;
        }
    }
    return keys;
}

/**
 * @brief Fusionne deux moitiés triées de idx sur des clés plates (tri stable).
 * @param keys Les clés, indexées par ligne.
 * @param asc true pour l'ordre croissant.
 * @param idx Les indices.
 * @param tmp Tampon de même taille.
 * @param bounds lo, mid puis hi (fin exclue).
 */
static void merge_keys(const double *keys, bool asc, size_t *idx, size_t *tmp, const size_t *bounds)
{
    size_t a = bounds[0];
    size_t b = bounds[1];
    size_t k = a;

    while (a < bounds[1] && b < bounds[2]){
        bool right = asc ? keys[idx[a]] > keys[idx[b]] : keys[idx[a]] < keys[idx[b]];

        tmp[k++] = right ? idx[b++] : idx[a++];
    }
    while (a < bounds[1])
        tmp[k++] = idx[a++];
    while (b < bounds[2])
        tmp[k++] = idx[b++];
    memcpy(idx + bounds[0], tmp + bounds[0], (bounds[2] - bounds[0]) * sizeof(size_t));
}

/**
 * @brief Tri fusion récursif de idx sur des clés plates.
 * @param keys Les clés.
 * @param asc true pour l'ordre croissant.
 * @param idx Les indices.
 * @param tmp Tampon de même taille.
 * @param lo Début.
 * @param hi Fin (exclue).
 */
static void msort_keys(const double *keys, bool asc, size_t *idx, size_t *tmp, size_t lo, size_t hi)
{
    size_t bounds[3] = {lo, lo + (hi - lo) / 2, hi};

    if (hi - lo < 2)
        return;
    msort_keys(keys, asc, idx, tmp, lo, bounds[1]);
    msort_keys(keys, asc, idx, tmp, bounds[1], hi);
    merge_keys(keys, asc, idx, tmp, bounds);
}

/**
 * @brief Indices des lignes triées par une colonne (tri stable, manquantes à la fin).
 * @param c La colonne de tri.
 * @param n Nombre de lignes.
 * @param asc true pour l'ordre croissant.
 * @return Le tableau de n indices (à libérer), ou NULL (df_error).
 */
size_t *sort_indices(const column_t *c, size_t n, bool asc)
{
    size_t *idx = malloc(2 * (n + 1) * sizeof(size_t));
    double *keys;

    if (!idx){
        set_error("sort_indices: out of memory");
        return NULL;
    }
    for (size_t r = 0; r < n; r++)
        idx[r] = r;
    keys = extract_keys(c, n);
    if (keys)
        msort_keys(keys, asc, idx, idx + n, 0, n);
    else
        msort(c, asc, idx, idx + n, 0, n);
    free(keys);
    return idx;
}

/**
 * @brief Fin de la série de lignes de même valeur qui commence à from.
 * @param c La colonne de tri.
 * @param idx Les indices triés.
 * @param from Début de la série.
 * @param n Nombre d'indices.
 * @return L'indice (exclu) de fin de la série.
 */
size_t run_end(const column_t *c, const size_t *idx, size_t from, size_t n)
{
    size_t j = from + 1;

    while (j < n && column_compare(c, idx[from], idx[j]) == 0)
        j++;
    return j;
}

/**
 * @brief Trie les lignes par une colonne.
 * @param df Le dataframe.
 * @param column La colonne de tri.
 * @param ascending true pour l'ordre croissant, false pour décroissant.
 * @return Le nouveau dataframe trié, ou NULL (df_error).
 * @note Le tri est stable (les égalités gardent leur ordre) et les valeurs manquantes
 * sont toujours à la fin.
 */
dataframe_t *df_sort(const dataframe_t *df, const char *column, bool ascending)
{
    column_t *c = df_find(df, column);
    size_t *idx = c ? sort_indices(c, df->nrows, ascending) : NULL;
    dataframe_t *out = idx ? df_gather(df, idx, df->nrows) : NULL;

    free(idx);
    return out;
}
