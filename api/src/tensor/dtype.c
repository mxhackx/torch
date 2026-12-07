/**
 * @file
 * @brief Tailles, noms et promotion des dtypes.
 */
#include "main.h"

/** @brief Taille de chaque dtype. */
const size_t dt_sizes[DT_COUNT] = {
    #define X(enu, type, name, kind) [enu] = sizeof(type),
    #include "dtype_list.def"
    #undef X
};

/** @brief Nom de chaque dtype. */
char *const dt_names[DT_COUNT] = {
    #define X(enu, type, name, kind) #name,
    #include "dtype_list.def"
    #undef X
};

/** @brief Table de promotion. */
const dtype_t dt_promo[DT_COUNT][DT_COUNT] = {
    {DT_BOOL, DT_UINT8, DT_INT32, DT_INT64, DT_FLOAT32, DT_FLOAT64},
    {DT_UINT8, DT_UINT8, DT_INT32, DT_INT64, DT_FLOAT32, DT_FLOAT64},
    {DT_INT32, DT_INT32, DT_INT32, DT_INT64, DT_FLOAT32, DT_FLOAT64},
    {DT_INT64, DT_INT64, DT_INT64, DT_INT64, DT_FLOAT32, DT_FLOAT64},
    {DT_FLOAT32, DT_FLOAT32, DT_FLOAT32, DT_FLOAT32, DT_FLOAT32, DT_FLOAT64},
    {DT_FLOAT64, DT_FLOAT64, DT_FLOAT64, DT_FLOAT64, DT_FLOAT64, DT_FLOAT64}
};

/**
 * @brief Retourne la taille d'un élément.
 *
 * @param d Valeur d'un dtype.
 * @return La taille en octets, ou 0 si le dtype est invalide.
 */
size_t dtype_size(int d)
{
    if (!dtype_is_valid(d)) {
        set_error("dtype_size: invalid dtype %d", d);
        return 0;
    }
    return dt_sizes[d];
}

/**
 * @brief Retourne le nom d'un dtype.
 *
 * @param d Valeur d'un dtype.
 * @return Le nom, ou NULL si le dtype est invalide.
 */
const char *dtype_name(int d)
{
    if (!dtype_is_valid(d)) {
        set_error("dtype_name: invalid dtype %d", d);
        return NULL;
    }
    return dt_names[d];
}

/**
 * @brief Donne le type du résultat entre deux dtypes.
 *
 * @param a Premier dtype.
 * @param b Second dtype.
 * @return Le dtype promu, ou -1 si un dtype est invalide.
 */
int dtype_promote(int a, int b)
{
    if (!dtype_is_valid(a) || !dtype_is_valid(b)) {
        set_error("dtype_promote: invalid dtype (%d, %d)", a, b);
        return -1;
    }
    return dt_promo[a][b];
}

/** @brief Lit *p avec son dtype d, puis convertit la valeur en type T. */
#define READ_AS(T, p, d) \
    ((d) == DT_INT32 ? (T)*(const int32_t *)(p) : \
     (d) == DT_INT64 ? (T)*(const int64_t *)(p) : \
     (d) == DT_FLOAT32 ? (T)*(const float *)(p) : \
     (d) == DT_FLOAT64 ? (T)*(const double *)(p) : \
     (T)*(const uint8_t *)(p))

/** @brief -1, 0 ou 1 selon l'ordre de x et y. */
#define ORDER(x, y) ((x) < (y) ? -1 : (x) == (y) ? 0 : 1)

/**
 * @brief Compare deux éléments de dtypes éventuellement différents.
 *
 * Chaque élément est lu avec son propre dtype puis converti vers le dtype
 * promu (dtype_promote) avant la comparaison.
 *
 * @param va Adresse du premier élément.
 * @param vb Adresse du second élément.
 * @param da Dtype du premier élément.
 * @param db Dtype du second élément.
 * @return -1 si va < vb, 0 si égaux, 1 si va > vb, 2 si non comparables
 *         (pointeur NULL, dtype invalide ou NaN).
 */
int dtype_compare(const void *va, const void *vb, dtype_t da, dtype_t db)
{
    int dtype = dtype_promote(da, db);

    if (dtype == -1)
        return 2;
    if (!va || !vb) {
        set_error("dtype_compare: NULL element pointer");
        return 2;
    }
    switch (dtype){
        case DT_BOOL:
        case DT_UINT8:
        case DT_INT32:
        case DT_INT64: {
            int64_t x = READ_AS(int64_t, va, da);
            int64_t y = READ_AS(int64_t, vb, db);
            return ORDER(x, y);
        }
        case DT_FLOAT32: {
            float x = READ_AS(float, va, da);
            float y = READ_AS(float, vb, db);
            return x != x || y != y ? 2 : ORDER(x, y);
        }
        case DT_FLOAT64: {
            double x = READ_AS(double, va, da);
            double y = READ_AS(double, vb, db);
            return x != x || y != y ? 2 : ORDER(x, y);
        }
        default:
            return 2;
    }
}

/**
 * @brief Indique si une conversion suit la promotion.
 *
 * @param from Dtype d'origine.
 * @param to Dtype visé.
 * @return Non nul si la conversion est permise.
 */
int dtype_can_cast(int from, int to){
    if (!dtype_is_valid(from) || !dtype_is_valid(to)) {
        set_error("dtype_can_cast: invalid dtype (%d, %d)", from, to);
        return 0;
    }
    return dtype_promote(from, to) == to;
}
