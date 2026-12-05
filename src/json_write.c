#include "json.h"

#include <assert.h>
#include <float.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct
{
    char *data;
    size_t length;
    size_t capacity;
    const json_alloc *alloc;
    json_write_flag flags;
    json_write_err error;
} JsonOutput;

static bool json_output_error(JsonOutput *output, uint32_t code, const char *message)
{
    output->error = (json_write_err){code, message};
    return false;
}

static bool json_output_reserve(JsonOutput *output, size_t length)
{
    if (length <= output->capacity - output->length)
        return true;
    if (length > SIZE_MAX - output->length)
        return json_output_error(output, JSON_WRITE_ERROR_MEMORY_ALLOCATION, "output size overflow");

    size_t needed = output->length + length;
    size_t capacity = output->capacity ? output->capacity : 128;
    while (capacity < needed)
    {
        if (capacity > SIZE_MAX / 2)
        {
            capacity = needed;
            break;
        }
        capacity *= 2;
    }
    char *data;
    if (!output->alloc)
        data = realloc(output->data, capacity);
    else if (output->data)
        data = output->alloc->realloc(output->alloc->ctx, output->data, output->capacity, capacity);
    else
        data = output->alloc->malloc(output->alloc->ctx, capacity);
    if (!data)
        return json_output_error(output, JSON_WRITE_ERROR_MEMORY_ALLOCATION, "memory allocation failed");
    output->data = data;
    output->capacity = capacity;
    return true;
}

static bool json_output_bytes(JsonOutput *output, const char *bytes, size_t length)
{
    if (!length)
        return true;
    if (!json_output_reserve(output, length))
        return false;
    memcpy(output->data + output->length, bytes, length);
    output->length += length;
    return true;
}

static bool json_output_byte(JsonOutput *output, char byte)
{
    if (!json_output_reserve(output, 1))
        return false;
    output->data[output->length++] = byte;
    return true;
}

static void json_output_free(JsonOutput *output)
{
    if (!output->data)
        return;
    if (output->alloc)
        output->alloc->free(output->alloc->ctx, output->data);
    else
        free(output->data);
}

static bool json_output_indent(JsonOutput *output, unsigned depth)
{
    if (!(output->flags & JSON_WRITE_PRETTY))
        return true;
    size_t spaces = depth * 4;
    if (!json_output_reserve(output, spaces + 1))
        return false;
    output->data[output->length++] = '\n';
    memset(output->data + output->length, ' ', spaces);
    output->length += spaces;
    return true;
}

static void json_unicode_escape(uint32_t code, char out[6])
{
    static const char hex[] = "0123456789ABCDEF";
    out[0] = '\\';
    out[1] = 'u';
    out[2] = hex[(code >> 12) & 15];
    out[3] = hex[(code >> 8) & 15];
    out[4] = hex[(code >> 4) & 15];
    out[5] = hex[code & 15];
}

static bool json_output_string(JsonOutput *output, const char *value, size_t length)
{
    static const char escapes[32] = {[8] = 'b', [9] = 't', [10] = 'n', [12] = 'f', [13] = 'r'};
    if (!value)
        return json_output_error(output, JSON_WRITE_ERROR_INVALID_STRING, "missing string");
    if (!json_output_byte(output, '"'))
        return false;

    size_t start = 0;
    for (size_t i = 0; i < length;)
    {
        unsigned byte = (unsigned char)value[i];
        if (byte >= ' ' && byte < 0x80 && byte != '"' && byte != '\\')
        {
            ++i;
            continue;
        }

        size_t count = 1;
        uint32_t code = byte;
        if (byte >= 0x80)
        {
            count = json_decode_utf8(value + i, length - i, &code);
            if (!count || count > length - i)
                return json_output_error(output, JSON_WRITE_ERROR_INVALID_STRING, "invalid UTF-8 sequence");
            if (!(output->flags & JSON_WRITE_ESCAPE_UNICODE))
            {
                i += count;
                continue;
            }
        }

        char escaped[12];
        size_t escaped_length;
        if (byte == '"' || byte == '\\' || (byte < ' ' && escapes[byte]))
        {
            escaped[0] = '\\';
            escaped[1] = byte < ' ' ? escapes[byte] : (char)byte;
            escaped_length = 2;
        }
        else if (code < 0x10000)
        {
            json_unicode_escape(code, escaped);
            escaped_length = 6;
        }
        else
        {
            code -= 0x10000;
            json_unicode_escape(0xd800 + (code >> 10), escaped);
            json_unicode_escape(0xdc00 + (code & 0x3ff), escaped + 6);
            escaped_length = 12;
        }
        if (!json_output_bytes(output, value + start, i - start) || !json_output_bytes(output, escaped, escaped_length))
            return false;
        i += count;
        start = i;
    }
    return json_output_bytes(output, value + start, length - start) && json_output_byte(output, '"');
}

static char *json_decimal_uint(char *end, uint64_t value)
{
    do
    {
        *--end = (char)('0' + value % 10);
        value /= 10;
    } while (value);
    return end;
}

/* Binary64 midpoint arithmetic after decimal scaling needs at most 27 32-bit limbs. */
typedef struct
{
    uint32_t limbs[28];
    unsigned count;
} JsonBigUInt;

static void json_big_init(JsonBigUInt *number, uint64_t small)
{
    number->limbs[0] = (uint32_t)small;
    number->limbs[1] = (uint32_t)(small >> 32);
    number->count = number->limbs[1] ? 2 : 1;
}

static void json_big_multiply(JsonBigUInt *number, uint32_t factor)
{
    uint64_t carry = 0;
    for (unsigned i = 0; i < number->count; ++i)
    {
        uint64_t result = (uint64_t)number->limbs[i] * factor + carry;
        number->limbs[i] = (uint32_t)result;
        carry = result >> 32;
    }
    if (carry)
    {
        assert(number->count < sizeof(number->limbs) / sizeof(number->limbs[0]));
        number->limbs[number->count++] = (uint32_t)carry;
    }
}

static void json_big_power5(JsonBigUInt *number, unsigned exponent)
{
    static const uint32_t powers[] = {1, 5, 25, 125, 625, 3125, 15625, 78125, 390625, 1953125, 9765625, 48828125, 244140625};
    while (exponent >= 13)
    {
        json_big_multiply(number, 1220703125);
        exponent -= 13;
    }
    if (exponent)
        json_big_multiply(number, powers[exponent]);
}

static void json_big_shift(JsonBigUInt *number, unsigned exponent)
{
    unsigned words = exponent / 32;
    unsigned bits = exponent % 32;
    if (bits)
        json_big_multiply(number, UINT32_C(1) << bits);
    if (words)
    {
        assert(number->count + words <= sizeof(number->limbs) / sizeof(number->limbs[0]));
        memmove(number->limbs + words, number->limbs, number->count * sizeof(number->limbs[0]));
        memset(number->limbs, 0, words * sizeof(number->limbs[0]));
        number->count += words;
    }
}

static int json_big_compare(const JsonBigUInt *left, const JsonBigUInt *right)
{
    if (left->count != right->count)
        return left->count < right->count ? -1 : 1;
    for (unsigned i = left->count; i-- > 0;)
        if (left->limbs[i] != right->limbs[i])
            return left->limbs[i] < right->limbs[i] ? -1 : 1;
    return 0;
}

static void json_big_subtract(JsonBigUInt *result, const JsonBigUInt *left, const JsonBigUInt *right)
{
    uint64_t borrow = 0;
    for (unsigned i = 0; i < right->count; ++i)
    {
        uint64_t difference = (uint64_t)left->limbs[i] - right->limbs[i] - borrow;
        result->limbs[i] = (uint32_t)difference;
        borrow = difference >> 63;
    }
    for (unsigned i = right->count; i < left->count; ++i)
    {
        uint64_t difference = (uint64_t)left->limbs[i] - borrow;
        result->limbs[i] = (uint32_t)difference;
        borrow = difference >> 63;
    }
    assert(!borrow);
    result->count = left->count;
    while (result->count > 1 && !result->limbs[result->count - 1])
        --result->count;
}

static unsigned json_big_take_digit(JsonBigUInt *value, const JsonBigUInt *divisor)
{
    if (value->count <= 2)
    {
        if (divisor->count > value->count)
            return 0;
        uint64_t numerator = value->limbs[0];
        uint64_t denominator = divisor->limbs[0];
        if (value->count == 2)
            numerator |= (uint64_t)value->limbs[1] << 32;
        if (divisor->count == 2)
            denominator |= (uint64_t)divisor->limbs[1] << 32;
        unsigned digit = (unsigned)(numerator / denominator);
        json_big_init(value, numerator % denominator);
        return digit;
    }
    unsigned digit = 0;
    while (json_big_compare(value, divisor) >= 0)
    {
        json_big_subtract(value, value, divisor);
        ++digit;
    }
    return digit;
}

static size_t json_shortest_digits(uint64_t mantissa, int binary_exponent, int *exponent, char digits[17])
{
    int top_bit = 52;
    while (!(mantissa >> top_bit))
        --top_bit;
    /* 78913 / 262144 approximates log10(2) closely enough to find the decade of 2^n for binary64. */
    int estimate = (binary_exponent + top_bit) * 78913;
    int decimal_exponent = estimate >= 0 ? estimate / 262144 : (estimate - 262143) / 262144;

    /* Start with the exact value and both halfway distances in units of 2^(binary_exponent - 2).
       At a normal power of two above the smallest normal, the prior float is twice as close. */
    bool asymmetric = mantissa == (UINT64_C(1) << 52) && binary_exponent > -1074;
    bool inclusive = (mantissa & 1) == 0;
    JsonBigUInt value, divisor, upper_margin, lower_margin;
    json_big_init(&value, mantissa * 4);
    json_big_init(&divisor, 1);
    json_big_init(&upper_margin, 2);
    if (asymmetric)
        json_big_init(&lower_margin, 1);
    if (decimal_exponent > 0)
        json_big_power5(&divisor, (unsigned)decimal_exponent);
    else if (decimal_exponent < 0)
    {
        unsigned power = (unsigned)-decimal_exponent;
        json_big_power5(&value, power);
        json_big_power5(&upper_margin, power);
        if (asymmetric)
            json_big_power5(&lower_margin, power);
    }
    int shift = binary_exponent - 2 - decimal_exponent;
    if (shift >= 0)
    {
        json_big_shift(&value, (unsigned)shift);
        json_big_shift(&upper_margin, (unsigned)shift);
        if (asymmetric)
            json_big_shift(&lower_margin, (unsigned)shift);
    }
    else
        json_big_shift(&divisor, (unsigned)-shift);

    /* Correct the exponent estimate so the first digit is between 1 and 9. */
    JsonBigUInt ten = divisor;
    json_big_multiply(&ten, 10);
    if (json_big_compare(&value, &ten) >= 0)
    {
        divisor = ten;
        ++decimal_exponent;
    }
    assert(json_big_compare(&value, &divisor) >= 0);
    const JsonBigUInt *lower = asymmetric ? &lower_margin : &upper_margin;
    size_t length = 0;
    for (;;)
    {
        unsigned digit = json_big_take_digit(&value, &divisor);
        assert(digit <= 9 && length < 17);
        digits[length++] = (char)('0' + digit);

        /* The truncated or incremented decimal is usable once it falls in the rounding interval. */
        int below = json_big_compare(&value, lower);
        JsonBigUInt gap;
        json_big_subtract(&gap, &divisor, &value);
        int above = json_big_compare(&gap, &upper_margin);
        bool round_down = below < 0 || (inclusive && below == 0);
        bool round_up = above < 0 || (inclusive && above == 0);
        if (round_down || round_up)
        {
            int nearest = round_down && round_up ? json_big_compare(&value, &gap) : 0;
            if (round_up && (!round_down || nearest > 0 || (nearest == 0 && (digit & 1))))
            {
                while (length && digits[length - 1] == '9')
                    --length;
                if (length)
                    ++digits[length - 1];
                else
                {
                    digits[length++] = '1';
                    ++decimal_exponent;
                }
            }
            break;
        }
        json_big_multiply(&value, 10);
        json_big_multiply(&upper_margin, 10);
        if (asymmetric)
            json_big_multiply(&lower_margin, 10);
    }
    *exponent = decimal_exponent;
    return length;
}

static size_t json_decimal_real(double real, char out[32])
{
    _Static_assert(sizeof(double) == sizeof(uint64_t) && DBL_MANT_DIG == 53 && DBL_MAX_EXP == 1024,
        "JSON real serialization requires binary64");
    uint64_t bits;
    memcpy(&bits, &real, sizeof(bits));
    unsigned biased_exponent = (unsigned)((bits >> 52) & 0x7ff);
    if (biased_exponent == 0x7ff)
        return 0;
    char *end = out;
    if (bits >> 63)
        *end++ = '-';
    uint64_t mantissa = bits & ((UINT64_C(1) << 52) - 1);
    if (!mantissa && !biased_exponent)
    {
        memcpy(end, "0.0", 3);
        return (size_t)(end + 3 - out);
    }
    int binary_exponent = -1074;
    if (biased_exponent)
    {
        mantissa |= UINT64_C(1) << 52;
        binary_exponent = (int)biased_exponent - 1075;
    }

    char digits[17];
    int exponent;
    size_t length = json_shortest_digits(mantissa, binary_exponent, &exponent, digits);
    int point = exponent + 1;
    if (exponent < -6 || exponent >= 21)
    {
        *end++ = digits[0];
        if (length > 1)
        {
            *end++ = '.';
            memcpy(end, digits + 1, length - 1);
            end += length - 1;
        }
        *end++ = 'e';
        if (exponent < 0)
        {
            *end++ = '-';
            exponent = -exponent;
        }
        char exponent_digits[3];
        char *begin = json_decimal_uint(exponent_digits + 3, (unsigned)exponent);
        size_t count = (size_t)(exponent_digits + 3 - begin);
        memcpy(end, begin, count);
        end += count;
    }
    else if (point <= 0)
    {
        *end++ = '0';
        *end++ = '.';
        memset(end, '0', (size_t)-point);
        end -= point;
        memcpy(end, digits, length);
        end += length;
    }
    else if ((size_t)point >= length)
    {
        memcpy(end, digits, length);
        end += length;
        memset(end, '0', (size_t)point - length);
        end += (size_t)point - length;
        *end++ = '.';
        *end++ = '0';
    }
    else
    {
        memcpy(end, digits, (size_t)point);
        end += point;
        *end++ = '.';
        memcpy(end, digits + point, length - (size_t)point);
        end += length - (size_t)point;
    }
    return (size_t)(end - out);
}

static bool json_output_value(JsonOutput *output, const json_val *value, unsigned depth)
{
    if (!value)
        return json_output_error(output, JSON_WRITE_ERROR_INVALID_VALUE_TYPE, "missing value");
    switch (value->kind)
    {
    case JSON_NULL:
        return json_output_bytes(output, "null", 4);
    case JSON_FALSE:
        return json_output_bytes(output, "false", 5);
    case JSON_TRUE:
        return json_output_bytes(output, "true", 4);
    case JSON_UINT:
    case JSON_SINT:
    {
        char digits[21];
        bool negative = value->kind == JSON_SINT && json_get_sint(value) < 0;
        uint64_t magnitude = value->kind == JSON_SINT ? (uint64_t)json_get_sint(value) : json_get_uint(value);
        char *end = digits + sizeof(digits);
        char *start = json_decimal_uint(end, negative ? 0 - magnitude : magnitude);
        if (negative)
            *--start = '-';
        return json_output_bytes(output, start, (size_t)(end - start));
    }
    case JSON_REAL:
    {
        char number[32];
        size_t length = json_decimal_real(json_get_real(value), number);
        if (!length)
            return json_output_error(output, JSON_WRITE_ERROR_NAN_OR_INF, "non-finite real number");
        return json_output_bytes(output, number, length);
    }
    case JSON_STR:
        return json_output_string(output, json_get_str(value), json_get_len(value));
    case JSON_RAW:
        return json_output_bytes(output, json_get_raw(value), json_get_len(value));
    case JSON_ARR:
    case JSON_OBJ:
        break;
    default:
        return json_output_error(output, JSON_WRITE_ERROR_INVALID_VALUE_TYPE, "invalid value type");
    }

    if (depth >= JSON_MAX_DEPTH)
        return json_output_error(output, JSON_WRITE_ERROR_DEPTH, "maximum nesting depth exceeded");
    bool object = value->kind == JSON_OBJ;
    if (!json_output_byte(output, object ? '{' : '['))
        return false;
    size_t count = object ? json_obj_size(value) : json_arr_size(value);
    if (count)
    {
        json_obj_iter iter;
        if (object)
            iter = json_obj_iter_with(value);
        for (size_t i = 0; i < count; ++i)
        {
            if ((i && !json_output_byte(output, ',')) || !json_output_indent(output, depth + 1))
                return false;
            const json_val *child;
            if (object)
            {
                const json_val *key = json_obj_iter_next(&iter);
                if (!json_output_string(output, json_get_str(key), json_get_len(key)) || !json_output_byte(output, ':') ||
                    ((output->flags & JSON_WRITE_PRETTY) && !json_output_byte(output, ' ')))
                    return false;
                child = json_obj_iter_get_val(key);
            }
            else
                child = json_arr_get(value, i);
            if (!json_output_value(output, child, depth + 1))
                return false;
        }
        if (!json_output_indent(output, depth))
            return false;
    }
    return json_output_byte(output, object ? '}' : ']');
}

static bool json_output_build(JsonOutput *output, const json_val *value)
{
    if (!value || (output->alloc && (!output->alloc->malloc || !output->alloc->realloc || !output->alloc->free)))
        return json_output_error(output, JSON_WRITE_ERROR_INVALID_PARAMETER, "invalid write parameter");
    if (!json_output_value(output, value, 0))
        return false;
    if ((output->flags & JSON_WRITE_NEWLINE_AT_END) && !json_output_byte(output, '\n'))
        return false;
    if (!json_output_reserve(output, 1))
        return false;
    output->data[output->length] = '\0';
    return true;
}

char *json_val_write(const json_val *value, json_write_flag flags, size_t *length)
{
    JsonOutput output = {.flags = flags};
    bool written = json_output_build(&output, value);
    if (length)
        *length = written ? output.length : 0;
    if (!written)
    {
        json_output_free(&output);
        return NULL;
    }
    return output.data;
}

char *json_mut_val_write(const json_mut_val *value, json_write_flag flags, size_t *length)
{
    return json_val_write(value, flags, length);
}

char *json_mut_write(const json_mut_doc *doc, json_write_flag flags, size_t *length)
{
    return json_val_write(json_doc_get_root(doc), flags, length);
}

bool json_mut_write_file(const char *path, const json_mut_doc *doc, json_write_flag flags, const json_alloc *alloc, json_write_err *error)
{
    JsonOutput output = {.alloc = alloc, .flags = flags};
    bool written;
    if (!path || !*path)
        written = json_output_error(&output, JSON_WRITE_ERROR_INVALID_PARAMETER, "missing file path");
    else
        written = json_output_build(&output, json_doc_get_root(doc));

    if (written)
    {
        FILE *file = fopen(path, "wb");
        if (!file)
            written = json_output_error(&output, JSON_WRITE_ERROR_FILE_OPEN, "failed to open file");
        else
        {
            bool complete = fwrite(output.data, 1, output.length, file) == output.length;
            if (fclose(file) || !complete)
                written = json_output_error(&output, JSON_WRITE_ERROR_FILE_WRITE, "failed to write file");
        }
    }
    json_output_free(&output);
    if (error)
        *error = output.error;
    return written;
}
