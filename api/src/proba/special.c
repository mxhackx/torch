/**
 * @file
 * @brief Fonctions spéciales : gamma et bêta incomplètes régularisées, inversion monotone.
 */
#include "main.h"

/** @brief Nombre maximal d'itérations des séries et des fractions continues. */
#define SPECIAL_MAX_ITER 2000

/** @brief Précision relative visée par les séries et les fractions continues. */
#define SPECIAL_EPS 1e-16

/**
 * @brief Série de P(a, x), valable pour x < a + 1.
 * @param a Paramètre de forme, strictement positif.
 * @param x Borne, dans [0, a + 1[.
 * @return P(a, x).
 */
static double gamma_series(double a, double x)
{
    double term = 1.0 / a;
    double sum = term;

    for (int n = 1; n < SPECIAL_MAX_ITER; n++){
        term *= x / (a + n);
        sum += term;
        if (fabs(term) < fabs(sum) * SPECIAL_EPS)
            break;
    }
    return sum * exp(-x + a * log(x) - lgamma(a));
}

/**
 * @brief Fraction continue de Q(a, x) = 1 - P(a, x), valable pour x >= a + 1 (Lentz).
 * @param a Paramètre de forme, strictement positif.
 * @param x Borne, au moins a + 1.
 * @return Q(a, x).
 */
static double gamma_fraction(double a, double x)
{
    const double tiny = 1e-300;
    double b = x + 1.0 - a;
    double c = 1.0 / tiny;
    double d = 1.0 / b;
    double h = d;
    double an;
    double delta;

    for (int i = 1; i < SPECIAL_MAX_ITER; i++){
        an = -i * (i - a);
        b += 2.0;
        d = an * d + b;
        d = fabs(d) < tiny ? tiny : d;
        c = b + an / c;
        c = fabs(c) < tiny ? tiny : c;
        d = 1.0 / d;
        delta = d * c;
        h *= delta;
        if (fabs(delta - 1.0) < SPECIAL_EPS)
            break;
    }
    return exp(-x + a * log(x) - lgamma(a)) * h;
}

/**
 * @brief Fonction gamma incomplète régularisée inférieure P(a, x).
 * @param a Paramètre de forme, strictement positif.
 * @param x Borne, positive ou nulle (l'infini donne 1).
 * @return P(a, x) dans [0, 1], ou NaN si a ou x est invalide.
 */
double proba_gamma_inc(double a, double x)
{
    if (!(a > 0.0) || !(x >= 0.0) || isnan(a))
        return NAN;
    if (x == 0.0)
        return 0.0;
    if (isinf(x))
        return 1.0;
    return x < a + 1.0 ? gamma_series(a, x) : 1.0 - gamma_fraction(a, x);
}

/**
 * @brief Fraction continue de la bêta incomplète (Lentz).
 * @param a Premier paramètre, strictement positif.
 * @param b Second paramètre, strictement positif.
 * @param x Borne, dans ]0, 1[.
 * @return La fraction continue.
 */
static double beta_fraction(double a, double b, double x)
{
    const double tiny = 1e-300;
    double c = 1.0;
    double d = 1.0 - (a + b) * x / (a + 1.0);
    double h;
    double aa;
    double delta;

    d = fabs(d) < tiny ? tiny : d;
    d = 1.0 / d;
    h = d;
    for (int m = 1; m < SPECIAL_MAX_ITER; m++){
        aa = m * (b - m) * x / ((a + 2.0 * m - 1.0) * (a + 2.0 * m));
        d = 1.0 + aa * d;
        d = fabs(d) < tiny ? tiny : d;
        c = 1.0 + aa / c;
        c = fabs(c) < tiny ? tiny : c;
        d = 1.0 / d;
        h *= d * c;
        aa = -(a + m) * (a + b + m) * x / ((a + 2.0 * m) * (a + 2.0 * m + 1.0));
        d = 1.0 + aa * d;
        d = fabs(d) < tiny ? tiny : d;
        c = 1.0 + aa / c;
        c = fabs(c) < tiny ? tiny : c;
        d = 1.0 / d;
        delta = d * c;
        h *= delta;
        if (fabs(delta - 1.0) < SPECIAL_EPS)
            break;
    }
    return h;
}

/**
 * @brief Fonction bêta incomplète régularisée I_x(a, b).
 * @param a Premier paramètre, strictement positif.
 * @param b Second paramètre, strictement positif.
 * @param x Borne, dans [0, 1].
 * @return I_x(a, b) dans [0, 1], ou NaN si un paramètre est invalide.
 * @note La fraction continue converge vite pour x < (a + 1) / (a + b + 2) ; sinon
 * on utilise I_x(a, b) = 1 - I_(1-x)(b, a).
 */
double proba_beta_inc(double a, double b, double x)
{
    double front;

    if (!(a > 0.0) || !(b > 0.0) || !(x >= 0.0 && x <= 1.0))
        return NAN;
    if (x == 0.0 || x == 1.0)
        return x;
    front = exp(lgamma(a + b) - lgamma(a) - lgamma(b) + a * log(x) + b * log1p(-x));
    if (x < (a + 1.0) / (a + b + 2.0))
        return front * beta_fraction(a, b, x) / a;
    return 1.0 - front * beta_fraction(b, a, 1.0 - x) / b;
}

/**
 * @brief Cherche x >= 0 tel que f(x, param) = target, par bissection.
 * @param f Fonction monotone de x, de paramètre param.
 * @param param Paramètre passé à f.
 * @param target Valeur visée, comprise entre f(0) et la limite de f.
 * @param decreasing true si f décroît, false si elle croît.
 * @return Le x trouvé, ou l'infini si target est hors de portée de f.
 * @note On double une borne haute jusqu'à encadrer la cible, puis on coupe en deux
 * jusqu'à ce que les bornes soient adjacentes en double.
 */
double proba_invert(double (*f)(double x, double param), double param, double target,
                    bool decreasing)
{
    double lo = 0.0;
    double hi = 1.0;
    double mid;

    while (decreasing ? f(hi, param) > target : f(hi, param) < target){
        lo = hi;
        hi *= 2.0;
        if (hi > 1e300)
            return INFINITY;
    }
    for (int i = 0; i < 2000; i++){
        mid = 0.5 * (lo + hi);
        if (mid == lo || mid == hi)
            break;
        if (decreasing ? f(mid, param) > target : f(mid, param) < target)
            lo = mid;
        else
            hi = mid;
    }
    return 0.5 * (lo + hi);
}
