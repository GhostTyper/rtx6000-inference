#define _POSIX_C_SOURCE 200809L
#include "rtx.h"

#include <errno.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void rtx_error(RtxError *error, const char *format, ...)
{
    if (error == NULL)
        return;
    va_list arguments;
    va_start(arguments, format);
    vsnprintf(error->message, sizeof(error->message), format, arguments);
    va_end(arguments);
}

bool rtx_size_mul(size_t a, size_t b, size_t *result)
{
    if (a != 0 && b > SIZE_MAX / a)
        return false;
    *result = a * b;
    return true;
}

char *rtx_read_file(const char *path, size_t *length, RtxError *error)
{
    FILE *file = fopen(path, "rb");
    if (file == NULL)
    {
        rtx_error(error, "Cannot open %s: %s", path, strerror(errno));
        return NULL;
    }
    if (fseeko(file, 0, SEEK_END) != 0)
    {
        rtx_error(error, "Cannot seek %s", path);
        fclose(file);
        return NULL;
    }
    off_t size = ftello(file);
    if (size < 0 || (uint64_t)size > 1073741824 || fseeko(file, 0, SEEK_SET) != 0)
    {
        rtx_error(error, "Invalid or oversized input file %s", path);
        fclose(file);
        return NULL;
    }
    char *data = malloc((size_t)size + 1);
    if (data == NULL)
    {
        rtx_error(error, "Cannot allocate file buffer");
        fclose(file);
        return NULL;
    }
    if (fread(data, 1, (size_t)size, file) != (size_t)size)
    {
        rtx_error(error, "Cannot read %s", path);
        free(data);
        fclose(file);
        return NULL;
    }
    fclose(file);
    data[size] = 0;
    if (length != NULL)
        *length = (size_t)size;
    return data;
}
