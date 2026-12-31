/**
 * @file
 * @brief Prototypes du module random : générateur et tirages aléatoires.
 */
#ifndef RANDOM_PROTO_H
    #define RANDOM_PROTO_H
    #include "../../tensor/include/proto.h"
/* Générateur : un état par thread, reproductible avec random_seed */
API void random_seed(uint64_t seed);

/* Interne : entier brut de 64 bits, sert à tous les tirages (sans API) */
uint64_t random_next_u64(void);
/* Interne : réel uniforme sur [0, 1[ et entier uniforme sur [0, range[ sans biais (sans API) */
double random_next_double(void);
uint64_t random_below(uint64_t range);

/* Tirages de tenseurs */
API tensor_t *random_rand(uint8_t ndim, const uint64_t *shape, dtype_t dtype);
API tensor_t *random_randn(uint8_t ndim, const uint64_t *shape, dtype_t dtype);
API tensor_t *random_randint(uint8_t ndim, const uint64_t *shape, int64_t low, int64_t high);
API tensor_t *random_uniform(uint8_t ndim, const uint64_t *shape, dtype_t dtype,
                             double low, double high);
API tensor_t *random_normal(uint8_t ndim, const uint64_t *shape, dtype_t dtype,
                            double mean, double std);
API tensor_t *random_bernoulli(uint8_t ndim, const uint64_t *shape, double p);

API tensor_t *random_binomial(uint8_t ndim, const uint64_t *shape, int64_t n, double p);
API tensor_t *random_poisson(uint8_t ndim, const uint64_t *shape, double lambda);
API tensor_t *random_cauchy(uint8_t ndim, const uint64_t *shape, dtype_t dtype,
                            double x0, double gamma);

/* Échantillonnage et mélange */
API tensor_t *random_choice(const tensor_t *t, uint64_t count, bool replace,
                            const tensor_t *probs);
API tensor_t *random_permutation(uint64_t n);
API bool random_shuffle(tensor_t *t, int axis);

#endif
