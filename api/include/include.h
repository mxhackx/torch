#ifndef INCLUDE_H
    #define INCLUDE_H
    #include <stddef.h>
    #include <stdio.h>
    #include <stdint.h>
    #include <stdlib.h>
    #include <stdarg.h>
    #include <stdbool.h>
    #include <string.h>
    #define API __attribute__((visibility("default")))
    #define PRINTF_FMT(f, a) __attribute__((format(printf, f, a)))
#endif
