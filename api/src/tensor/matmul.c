/**
 * @file
 * @brief Produit scalaire et produit de matrices.
 */
#include "main.h"

/**
 * @brief Décrit un opérande comme une matrice.
 *
 * @param t Vecteur ou matrice.
 * @param is_left true pour l'opérande de gauche (un vecteur devient une ligne),
 * false pour celui de droite (un vecteur devient une colonne).
 * @param m Reçoit {lignes, colonnes, pas entre lignes, pas entre colonnes},
 * les pas en éléments.
 */
static void layout(const tensor_t *t, bool is_left, uint64_t m[4])
{
    if (t->ndim == 2){
        m[0] = t->shape[0];
        m[1] = t->shape[1];
        m[2] = t->strides[0];
        m[3] = t->strides[1];
    } else if (is_left){
        m[0] = 1;
        m[1] = t->shape[0];
        m[2] = 0;
        m[3] = t->strides[0];
    } else {
        m[0] = t->shape[0];
        m[1] = 1;
        m[2] = t->strides[0];
        m[3] = 0;
    }
}

/**
 * @brief Copie un opérande dans un tableau contigu, ligne par ligne.
 *
 * @param t Opérande valide.
 * @param m Sa disposition (voir layout).
 * @param as_float true : tableau de double, false : tableau de int64_t.
 * @param dst Tableau de m[0] * m[1] éléments de 8 octets.
 * @note Le switch sur le dtype est payé une fois par élément, pas à chaque
 * multiplication.
 */
static void unpack(const tensor_t *t, const uint64_t m[4], bool as_float, void *dst)
{
    const char *base = (const char *)storage_const_data(t->storage);
    size_t size = dtype_size(t->dtype);

    for (uint64_t r = 0; r < m[0]; r++)
        for (uint64_t c = 0; c < m[1]; c++){
            const char *e = base
                + (t->offset + r * m[2] + c * m[3]) * size;

            if (as_float)
                ((double *)dst)[r * m[1] + c] = READ_AS(double, e, t->dtype);
            else
                ((int64_t *)dst)[r * m[1] + c] = READ_AS(int64_t, e, t->dtype);
        }
}

/**
 * @brief Produit de deux tableaux d'entiers, ordre i, k, j.
 *
 * @param a Tableau rows x inner.
 * @param b Tableau inner x cols.
 * @param c Tableau rows x cols, à zéro au départ.
 * @param dims {rows, inner, cols}.
 * @note Les sommes bouclent modulo 2^64 (uint64_t), sans comportement indéfini.
 */
static void kernel_int(const int64_t *a, const int64_t *b, uint64_t *c,
    const uint64_t dims[3])
{
    for (uint64_t i = 0; i < dims[0]; i++)
        for (uint64_t k = 0; k < dims[1]; k++){
            uint64_t aik = (uint64_t)a[i * dims[1] + k];
            const int64_t *row_b = b + k * dims[2];
            uint64_t *row_c = c + i * dims[2];

            for (uint64_t j = 0; j < dims[2]; j++)
                row_c[j] += aik * (uint64_t)row_b[j];
        }
}

/**
 * @brief Produit de deux tableaux de flottants, ordre i, k, j.
 *
 * @param a Tableau rows x inner.
 * @param b Tableau inner x cols.
 * @param c Tableau rows x cols, à zéro au départ.
 * @param dims {rows, inner, cols}.
 * @note Pour un élément donné, les termes s'ajoutent dans l'ordre croissant
 * de k, comme avec une boucle j, i, k : le résultat est identique.
 */
static void kernel_float(const double *a, const double *b, double *c,
    const uint64_t dims[3])
{
    for (uint64_t i = 0; i < dims[0]; i++)
        for (uint64_t k = 0; k < dims[1]; k++){
            double aik = a[i * dims[1] + k];
            const double *row_b = b + k * dims[2];
            double *row_c = c + i * dims[2];

            for (uint64_t j = 0; j < dims[2]; j++)
                row_c[j] += aik * row_b[j];
        }
}

/**
 * @brief Moteur commun à dot et matmul, après vérification des dimensions.
 *
 * @param caller Nom de la fonction publique.
 * @param a Tenseur de gauche valide.
 * @param b Tenseur de droite valide.
 * @return Le produit, ou NULL en cas d'échec.
 * @note Les opérandes sont copiés dans des tableaux contigus de 8 octets par
 * élément (mémoire temporaire), puis multipliés dans l'ordre i, k, j pour
 * lire b ligne par ligne.
 */
static tensor_t *multiply(const char *caller, const tensor_t *a, const tensor_t *b)
{
    uint64_t ma[4];
    uint64_t mb[4];
    uint64_t dims[3];
    uint64_t shape[2] = {0};
    uint8_t ndim = 0;
    tensor_t *out;
    bool as_float;
    uint64_t *buf;
    uint64_t *res;

    layout(a, true, ma);
    layout(b, false, mb);
    if (ma[1] != mb[0]){
        set_error("%s: inner sizes differ (%" PRIu64 " and %" PRIu64 ")",
            caller, ma[1], mb[0]);
        return NULL;
    }
    dims[0] = ma[0];
    dims[1] = ma[1];
    dims[2] = mb[1];
    if (a->ndim == 2)
        shape[ndim++] = ma[0];
    if (b->ndim == 2)
        shape[ndim++] = mb[1];
    out = tensor_new(ndim, shape, dtype_promote(a->dtype, b->dtype));
    if (!out || !out->numel)
        return out;
    as_float = dtype_is_float(out->dtype);
    buf = calloc(ma[0] * ma[1] + mb[0] * mb[1] + out->numel, 8);
    if (!buf){
        set_error("%s: cannot allocate the work arrays", caller);
        tensor_release(out);
        return NULL;
    }
    res = buf + ma[0] * ma[1] + mb[0] * mb[1];
    unpack(a, ma, as_float, buf);
    unpack(b, mb, as_float, buf + ma[0] * ma[1]);
    if (as_float)
        kernel_float((double *)buf, (double *)(buf + ma[0] * ma[1]), (double *)res, dims);
    else
        kernel_int((int64_t *)buf, (int64_t *)(buf + ma[0] * ma[1]), res, dims);
    for (size_t n = 0; n < out->numel; n++)
        tensor_store_value((char *)storage_data(out->storage) + n * dtype_size(out->dtype),
            out->dtype, (int64_t)res[n], ((double *)res)[n]);
    free(buf);
    return out;
}

/**
 * @brief Produit scalaire de deux vecteurs.
 *
 * @param a Vecteur.
 * @param b Vecteur de même taille.
 * @return Un scalaire du dtype promu, ou NULL en cas d'échec.
 */
tensor_t *tensor_dot(const tensor_t *a, const tensor_t *b)
{
    if (!tensor_usable("tensor_dot", a) || !tensor_usable("tensor_dot", b))
        return NULL;
    if (a->ndim != 1 || b->ndim != 1){
        set_error("tensor_dot: expects 1 dim, got %u and %u", a->ndim, b->ndim);
        return NULL;
    }
    return multiply("tensor_dot", a, b);
}

/**
 * @brief Produit de matrices.
 *
 * @param a Vecteur ou matrice.
 * @param b Vecteur ou matrice.
 * @return Le produit du dtype promu, ou NULL en cas d'échec.
 * @note Un vecteur à gauche compte comme une ligne, à droite comme une colonne,
 * et cette dimension disparaît du résultat.
 * @note Les lots (plus de 2 dimensions) ne sont pas gérés.
 */
tensor_t *tensor_matmul(const tensor_t *a, const tensor_t *b)
{
    if (!tensor_usable("tensor_matmul", a) || !tensor_usable("tensor_matmul", b))
        return NULL;
    if (!a->ndim || a->ndim > 2 || !b->ndim || b->ndim > 2){
        set_error("tensor_matmul: expects 1 or 2 dims, got %u and %u", a->ndim, b->ndim);
        return NULL;
    }
    return multiply("tensor_matmul", a, b);
}
