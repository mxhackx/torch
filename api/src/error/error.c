#include "main.h"

#define ERR_BUF_SIZE 256

static _Thread_local char g_err[ERR_BUF_SIZE];

void set_error(const char *fmt, ...)
{
    va_list ap;

    va_start(ap, fmt);
    vsnprintf(g_err, sizeof g_err, fmt, ap);
    va_end(ap);
}

const char *last_error(void)
{
    return g_err;
}

void clear_error(void)
{
    g_err[0] = '\0';
}
