/**
 * @file
 * @brief Générateur xoshiro256** : état par thread, graine et tirage brut.
 */
#include "main.h"

/** @brief Graine utilisée tant que random_seed n'a pas été appelée. */
#define RANDOM_DEFAULT_SEED 0x5EEDULL

/** @brief État de xoshiro256** du thread courant, jamais entièrement nul. */
static _Thread_local uint64_t state[4];
/** @brief Vrai quand l'état du thread courant a été rempli. */
static _Thread_local bool seeded;

/**
 * @brief Donne le nombre suivant de la suite SplitMix64.
 *
 * @param x Compteur interne, avancé à chaque appel.
 * @return Un entier de 64 bits bien mélangé.
 * @note Sert seulement à remplir l'état de xoshiro256** depuis une graine.
 */
static uint64_t splitmix64(uint64_t *x)
{
    uint64_t z = (*x += 0x9e3779b97f4a7c15ULL);

    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

/**
 * @brief Rotation à gauche d'un entier de 64 bits.
 *
 * @param x Valeur à tourner.
 * @param k Nombre de bits, entre 1 et 63.
 * @return x tourné de k bits vers la gauche.
 */
static uint64_t rotl(uint64_t x, int k)
{
    return (x << k) | (x >> (64 - k));
}

/**
 * @brief Fixe la graine du générateur du thread courant.
 *
 * @param seed Graine : la même donne toujours la même suite.
 * @note Les quatre mots de l'état sont réécrits, donc l'appel remet la suite
 * à zéro. Chaque thread a son propre état.
 */
void random_seed(uint64_t seed)
{
    for (int i = 0; i < 4; i++)
        state[i] = splitmix64(&seed);
    seeded = true;
}

/**
 * @brief Tire l'entier suivant de 64 bits.
 *
 * @return Un entier uniforme sur 64 bits.
 * @note Sans appel préalable à random_seed, l'état est rempli avec
 * RANDOM_DEFAULT_SEED : la suite est alors reproductible.
 */
uint64_t random_next_u64(void)
{
    uint64_t result;
    uint64_t t;

    if (!seeded)
        random_seed(RANDOM_DEFAULT_SEED);
    result = rotl(state[1] * 5, 7) * 9;
    t = state[1] << 17;
    state[2] ^= state[0];
    state[3] ^= state[1];
    state[1] ^= state[2];
    state[0] ^= state[3];
    state[2] ^= t;
    state[3] = rotl(state[3], 45);
    return result;
}


/**
 * @brief Tire un réel uniforme sur [0, 1[ avec 53 bits de précision.
 *
 * @return Un double dans [0, 1[.
 */
double random_next_double(void)
{
    return (double)(random_next_u64() >> 11) * 0x1.0p-53;
}

/**
 * @brief Tire un entier uniforme sur [0, range[ sans biais.
 *
 * @param range Taille de la plage, strictement positive.
 * @return Un entier de [0, range[, ou 0 si range vaut 0.
 * @note Rejette les tirages de la zone incomplète : un simple modulo
 * favoriserait les petites valeurs quand range ne divise pas 2^64.
 */
uint64_t random_below(uint64_t range)
{
    uint64_t threshold;
    uint64_t x;

    if (range == 0)
        return 0;
    threshold = (0 - range) % range;
    do {
        x = random_next_u64();
    } while (x < threshold);
    return x % range;
}
