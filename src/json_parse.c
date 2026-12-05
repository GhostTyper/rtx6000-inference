#define _GNU_SOURCE
#include "json.h"

#include <locale.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef __SSE2__
#include <emmintrin.h>
#endif

typedef locale_t json_number_locale;

typedef struct
{
    json_doc *document;
    char *begin;
    char *at;
    char *end;
    json_read_flag flags;
    json_read_err *error;
    json_number_locale number_locale;
} JsonParser;

static void set_error(json_read_err *error, uint32_t code, const char *message, size_t position)
{
    if (error)
        *error = (json_read_err){code, message, position};
}

static json_val *parse_error(JsonParser *parser, uint32_t code, const char *message, const char *at)
{
    set_error(parser->error, code, message, (size_t)(at - parser->begin));
    return NULL;
}

static json_val *allocation_error(JsonParser *parser)
{
    if (json_doc_memory_limit_hit(parser->document))
        return parse_error(parser, JSON_READ_ERROR_MEMORY_LIMIT, "JSON memory limit exceeded", parser->at);
    return parse_error(parser, JSON_READ_ERROR_MEMORY_ALLOCATION, "memory allocation failed", parser->at);
}

static json_val *unexpected_end(JsonParser *parser)
{
    return parse_error(parser, JSON_READ_ERROR_UNEXPECTED_END, "unexpected end of data", parser->end);
}

static void skip_space(JsonParser *parser)
{
    while (parser->at != parser->end && (*parser->at == ' ' || *parser->at == '\n' || *parser->at == '\r' || *parser->at == '\t'))
        ++parser->at;
}

static int read_hex_quad(JsonParser *parser, const char *escape, const char *message)
{
    int result = 0;
    for (unsigned i = 0; i < 4; ++i)
    {
        if (parser->at == parser->end)
        {
            unexpected_end(parser);
            return -1;
        }
        unsigned char digit = (unsigned char)*parser->at;
        unsigned char lower = digit | 0x20;
        if (digit >= '0' && digit <= '9')
            result = result * 16 + digit - '0';
        else if (lower >= 'a' && lower <= 'f')
            result = result * 16 + lower - 'a' + 10;
        else
        {
            parse_error(parser, JSON_READ_ERROR_INVALID_STRING, message, escape);
            return -1;
        }
        ++parser->at;
    }
    return result;
}

static char *read_escape(JsonParser *parser, char *out)
{
    const char *start = parser->at - 1;
    if (parser->at == parser->end)
    {
        unexpected_end(parser);
        return NULL;
    }
    char escape = *parser->at++;
    if (escape == 'u')
    {
        int code = read_hex_quad(parser, start, "invalid escaped sequence in string");
        if (code < 0)
            return NULL;
        if (code >= 0xd800 && code <= 0xdbff)
        {
            size_t remaining = (size_t)(parser->end - parser->at);
            if (!remaining || (remaining == 1 && *parser->at == '\\'))
            {
                unexpected_end(parser);
                return NULL;
            }
            if (parser->at[0] != '\\' || parser->at[1] != 'u')
            {
                parse_error(parser, JSON_READ_ERROR_INVALID_STRING, "no low surrogate in string", start);
                return NULL;
            }
            parser->at += 2;
            int low = read_hex_quad(parser, start, "invalid escape in string");
            if (low < 0)
                return NULL;
            if (low < 0xdc00 || low > 0xdfff)
            {
                parse_error(parser, JSON_READ_ERROR_INVALID_STRING, "invalid low surrogate in string", start);
                return NULL;
            }
            code = 0x10000 + ((code - 0xd800) << 10) + (low - 0xdc00);
        }
        else if (code >= 0xdc00 && code <= 0xdfff)
        {
            parse_error(parser, JSON_READ_ERROR_INVALID_STRING, "invalid high surrogate in string", start);
            return NULL;
        }

        if (code <= 0x7f)
            *out++ = (char)code;
        else
        {
            if (code <= 0x7ff)
                *out++ = (char)(0xc0 | (code >> 6));
            else
            {
                if (code <= 0xffff)
                    *out++ = (char)(0xe0 | (code >> 12));
                else
                {
                    *out++ = (char)(0xf0 | (code >> 18));
                    *out++ = (char)(0x80 | ((code >> 12) & 0x3f));
                }
                *out++ = (char)(0x80 | ((code >> 6) & 0x3f));
            }
            *out++ = (char)(0x80 | (code & 0x3f));
        }
    }
    else
    {
        switch (escape)
        {
            case '"': case '\\': case '/': *out++ = escape; break;
            case 'b': *out++ = '\b'; break;
            case 'f': *out++ = '\f'; break;
            case 'n': *out++ = '\n'; break;
            case 'r': *out++ = '\r'; break;
            case 't': *out++ = '\t'; break;
            default:
                parse_error(parser, JSON_READ_ERROR_INVALID_STRING, "invalid escaped sequence in string", start);
                return NULL;
        }
    }
    return out;
}

static json_val *read_string(JsonParser *parser)
{
    /* Escape sequences only shrink the decoded string within the input buffer. */
    char *text = parser->at + 1;
    char *at = text;
    char *out = text;
    while (at != parser->end)
    {
#ifdef __SSE2__
        if (parser->end - at >= 16)
        {
            __m128i block = _mm_loadu_si128((const __m128i *)(const void *)at);
            __m128i special = _mm_or_si128(_mm_cmpeq_epi8(block, _mm_set1_epi8('"')), _mm_cmpeq_epi8(block, _mm_set1_epi8('\\')));
            special = _mm_or_si128(special, _mm_cmpgt_epi8(_mm_set1_epi8(0x20), block));
            unsigned mask = (unsigned)_mm_movemask_epi8(special);
            if (!mask)
            {
                if (out != at)
                    _mm_storeu_si128((__m128i *)(void *)out, block);
                out += 16;
                at += 16;
                continue;
            }
            size_t prefix = (size_t)__builtin_ctz(mask);
            if (out != at)
                memmove(out, at, prefix);
            out += prefix;
            at += prefix;
        }
#endif
        unsigned char byte = (unsigned char)*at;
        if (byte == '"')
        {
            *out = '\0';
            parser->at = at + 1;
            json_val *result = json_new_text(parser->document, JSON_STR, text, (size_t)(out - text));
            return result ? result : allocation_error(parser);
        }
        if (byte == '\\')
        {
            parser->at = at + 1;
            out = read_escape(parser, out);
            if (!out)
                return NULL;
            at = parser->at;
        }
        else if (byte < 0x20)
            return parse_error(parser, JSON_READ_ERROR_INVALID_STRING, "unexpected control character in string", at);
        else if (byte < 0x80)
        {
            if (out != at)
                *out = *at;
            ++out;
            ++at;
        }
        else
        {
            size_t remaining = (size_t)(parser->end - at);
            size_t width = json_decode_utf8(at, remaining, NULL);
            if (!width)
                return parse_error(parser, JSON_READ_ERROR_INVALID_STRING, "invalid UTF-8 encoding in string", at);
            if (width > remaining)
                return unexpected_end(parser);
            if (out != at)
                memmove(out, at, width);
            out += width;
            at += width;
        }
    }
    return unexpected_end(parser);
}

static bool is_digit(char byte)
{
    return byte >= '0' && byte <= '9';
}

static json_val *read_raw_number(JsonParser *parser, const char *start)
{
    size_t length = (size_t)(parser->at - start);
    char *copy = json_doc_text_alloc(parser->document, length + 1);
    if (!copy)
        return allocation_error(parser);
    memcpy(copy, start, length);
    copy[length] = '\0';
    json_val *result = json_new_text(parser->document, JSON_RAW, copy, length);
    return result ? result : allocation_error(parser);
}

static json_val *read_real(JsonParser *parser, char *start)
{
    if (!parser->number_locale)
    {
        parser->number_locale = newlocale(LC_NUMERIC_MASK, "C", (locale_t)0);
        if (!parser->number_locale)
            return allocation_error(parser);
    }

    /* The lexer bounded the token. Terminate it temporarily for strtod_l. */
    char delimiter = *parser->at;
    *parser->at = '\0';
    double value = strtod_l(start, NULL, parser->number_locale);
    *parser->at = delimiter;

    if (!isfinite(value))
    {
        if (parser->flags & JSON_READ_BIGNUM_AS_RAW)
            return read_raw_number(parser, start);
        return parse_error(parser, JSON_READ_ERROR_INVALID_NUMBER, "number is infinity when parsed as double", start);
    }
    json_val *result = json_mut_real(parser->document, value);
    return result ? result : allocation_error(parser);
}

static json_val *read_number(JsonParser *parser)
{
    char *start = parser->at;
    char *at = start;
    bool negative = *at == '-';
    if (negative)
        ++at;
    if (at == parser->end)
        return unexpected_end(parser);
    if (!is_digit(*at))
        return parse_error(parser, JSON_READ_ERROR_INVALID_NUMBER, "no digit after sign", at);

    uint64_t value = (unsigned)(*at++ - '0');
    bool overflow = false;
    if (value == 0)
    {
        if (at != parser->end && is_digit(*at))
            return parse_error(parser, JSON_READ_ERROR_INVALID_NUMBER, "number with leading zero is not allowed", at - 1);
    }
    else
    {
        while (at != parser->end && is_digit(*at))
        {
            unsigned digit = (unsigned)(*at++ - '0');
            if (value > UINT64_MAX / 10 || (value == UINT64_MAX / 10 && digit > UINT64_MAX % 10))
                overflow = true;
            value = value * 10 + digit;
        }
    }

    bool real = false;
    if (at != parser->end && *at == '.')
    {
        real = true;
        ++at;
        if (at == parser->end)
            return unexpected_end(parser);
        if (!is_digit(*at))
            return parse_error(parser, JSON_READ_ERROR_INVALID_NUMBER, "no digit after decimal point", at);
        do
            ++at;
        while (at != parser->end && is_digit(*at));
    }
    if (at != parser->end && (*at == 'e' || *at == 'E'))
    {
        real = true;
        ++at;
        if (at != parser->end && (*at == '+' || *at == '-'))
            ++at;
        if (at == parser->end)
            return unexpected_end(parser);
        if (!is_digit(*at))
            return parse_error(parser, JSON_READ_ERROR_INVALID_NUMBER, "no digit after exponent sign", at);
        do
            ++at;
        while (at != parser->end && is_digit(*at));
    }
    parser->at = at;

    if (real)
        return read_real(parser, start);
    if (overflow || (negative && value > (uint64_t)INT64_MAX + 1))
        return parser->flags & JSON_READ_BIGNUM_AS_RAW ? read_raw_number(parser, start) : read_real(parser, start);
    json_val *result;
    if (negative)
        result = json_mut_sint(parser->document, value == (uint64_t)INT64_MAX + 1 ? INT64_MIN : -(int64_t)value);
    else
        result = json_mut_uint(parser->document, value);
    return result ? result : allocation_error(parser);
}

static json_val *read_literal(JsonParser *parser, const char *word)
{
    const char *start = parser->at;
    for (const char *letter = word; *letter; ++letter)
    {
        if (parser->at == parser->end)
            return unexpected_end(parser);
        if (*parser->at != *letter)
            return parse_error(parser, JSON_READ_ERROR_LITERAL, "invalid literal", start);
        ++parser->at;
    }
    json_val *result = *word == 'n' ? json_mut_null(parser->document) : json_mut_bool(parser->document, *word == 't');
    return result ? result : allocation_error(parser);
}

static json_val *read_value(JsonParser *parser, unsigned depth);

static json_val *read_container(JsonParser *parser, unsigned depth, bool object)
{
    if (depth >= JSON_MAX_DEPTH)
        return parse_error(parser, JSON_READ_ERROR_DEPTH, "nesting depth limit exceeded", parser->at);
    json_val *container = object ? json_mut_obj(parser->document) : json_mut_arr(parser->document);
    if (!container)
        return allocation_error(parser);

    char close = object ? '}' : ']';
    ++parser->at;
    skip_space(parser);
    if (parser->at != parser->end && *parser->at == close)
    {
        ++parser->at;
        return container;
    }

    for (;;)
    {
        json_val *key = NULL;
        if (object)
        {
            if (parser->at == parser->end)
                return unexpected_end(parser);
            if (*parser->at != '"')
                return parse_error(parser, JSON_READ_ERROR_UNEXPECTED_CHARACTER, "unexpected character, expected a string key", parser->at);
            key = read_string(parser);
            if (!key)
                return NULL;
            skip_space(parser);
            if (parser->at == parser->end)
                return unexpected_end(parser);
            if (*parser->at != ':')
                return parse_error(parser, JSON_READ_ERROR_UNEXPECTED_CHARACTER, "unexpected character, expected ':' after key", parser->at);
            ++parser->at;
            skip_space(parser);
        }
        json_val *value = read_value(parser, depth + 1);
        if (!value)
            return NULL;
        if (!(object ? json_mut_obj_add(container, key, value) : json_mut_arr_append(container, value)))
            return allocation_error(parser);

        skip_space(parser);
        if (parser->at == parser->end)
            return unexpected_end(parser);
        char separator = *parser->at;
        if (separator == close)
        {
            ++parser->at;
            return container;
        }
        if (separator != ',')
            return parse_error(parser, JSON_READ_ERROR_UNEXPECTED_CHARACTER,
                               object ? "unexpected character, expected ',' or '}'" : "unexpected character, expected ',' or ']'", parser->at);
        const char *comma = parser->at++;
        skip_space(parser);
        if (parser->at != parser->end && *parser->at == close)
            return parse_error(parser, JSON_READ_ERROR_JSON_STRUCTURE, "trailing comma is not allowed", comma);
    }
}

static json_val *read_value(JsonParser *parser, unsigned depth)
{
    if (parser->at == parser->end)
        return unexpected_end(parser);
    switch (*parser->at)
    {
        case '{': return read_container(parser, depth, true);
        case '[': return read_container(parser, depth, false);
        case '"': return read_string(parser);
        case 't': return read_literal(parser, "true");
        case 'f': return read_literal(parser, "false");
        case 'n': return read_literal(parser, "null");
        case '-': case '0': case '1': case '2': case '3': case '4': case '5':
        case '6': case '7': case '8': case '9': return read_number(parser);
        default:
            return parse_error(parser, JSON_READ_ERROR_UNEXPECTED_CHARACTER, "unexpected character, expected a JSON value", parser->at);
    }
}

static json_doc *read_buffer(json_doc *document, char *data, size_t length, json_read_flag flags, json_read_err *error)
{
    JsonParser parser = {.document = document, .begin = data, .at = data, .end = data + length, .flags = flags, .error = error};
    skip_space(&parser);
    json_val *root;
    if (parser.at == parser.end)
        root = parse_error(&parser, JSON_READ_ERROR_EMPTY_CONTENT, "input data is empty", data);
    else
        root = read_value(&parser, 0);

    if (parser.number_locale)
    {
        freelocale(parser.number_locale);
    }
    if (root)
    {
        skip_space(&parser);
        if (parser.at == parser.end)
        {
            json_mut_doc_set_root(document, root);
            set_error(error, JSON_READ_SUCCESS, NULL, 0);
            return document;
        }
        parse_error(&parser, JSON_READ_ERROR_UNEXPECTED_CONTENT, "unexpected content after document", parser.at);
    }

    json_doc_free(document);
    return NULL;
}

static char *new_buffer(json_doc **document, size_t length, const json_alloc *allocator, json_read_err *error)
{
    *document = json_mut_doc_new(allocator);
    if (*document)
    {
        char *buffer = json_doc_text_alloc(*document, length + 1);
        if (buffer)
        {
            buffer[length] = '\0';
            return buffer;
        }
        json_doc_free(*document);
    }
    set_error(error, JSON_READ_ERROR_MEMORY_ALLOCATION, "memory allocation failed", 0);
    return NULL;
}

static bool validate_input(const char *data, size_t length, json_read_flag flags, json_read_err *error)
{
    if (!data || length > (size_t)PTRDIFF_MAX || (flags & ~JSON_READ_BIGNUM_AS_RAW))
    {
        set_error(error, JSON_READ_ERROR_INVALID_PARAMETER, "invalid JSON read parameter", 0);
        return false;
    }
    if (!length)
    {
        set_error(error, JSON_READ_ERROR_INVALID_PARAMETER, "input length is 0", 0);
        return false;
    }
    return true;
}

json_doc *json_read_opts(const char *data, size_t length, json_read_flag flags, const json_alloc *allocator, json_read_err *error)
{
    if (!validate_input(data, length, flags, error))
        return NULL;
    json_doc *document;
    char *buffer = new_buffer(&document, length, allocator, error);
    if (!buffer)
        return NULL;
    memcpy(buffer, data, length);
    return read_buffer(document, buffer, length, flags, error);
}

json_doc *json_read(const char *data, size_t length, json_read_flag flags)
{
    return json_read_opts(data, length, flags, NULL, NULL);
}

json_doc *json_read_inplace_bounded(char *data, size_t length, json_read_flag flags, size_t memory_limit, json_read_err *error)
{
    if (!validate_input(data, length, flags, error))
        return NULL;
    json_doc *document = json_mut_doc_new(NULL);
    if (!document)
    {
        set_error(error, JSON_READ_ERROR_MEMORY_ALLOCATION, "memory allocation failed", 0);
        return NULL;
    }
    if (memory_limit)
        json_doc_set_memory_limit(document, memory_limit);
    data[length] = '\0';
    return read_buffer(document, data, length, flags, error);
}

json_doc *json_read_inplace(char *data, size_t length, json_read_flag flags, json_read_err *error)
{
    return json_read_inplace_bounded(data, length, flags, 0, error);
}

json_doc *json_read_file(const char *path, json_read_flag flags, const json_alloc *allocator, json_read_err *error)
{
    if (!path || (flags & ~JSON_READ_BIGNUM_AS_RAW))
    {
        set_error(error, JSON_READ_ERROR_INVALID_PARAMETER, "invalid JSON read parameter", 0);
        return NULL;
    }
    FILE *file = fopen(path, "rb");
    if (!file)
    {
        set_error(error, JSON_READ_ERROR_FILE_OPEN, "cannot open the file", 0);
        return NULL;
    }
    long size = fseek(file, 0, SEEK_END) == 0 ? ftell(file) : -1;
    if (size < 0 || (uintmax_t)size > (size_t)PTRDIFF_MAX || fseek(file, 0, SEEK_SET) != 0)
    {
        fclose(file);
        set_error(error, JSON_READ_ERROR_FILE_READ, "cannot read the file", 0);
        return NULL;
    }
    json_doc *document;
    size_t length = (size_t)size;
    char *buffer = new_buffer(&document, length, allocator, error);
    if (!buffer)
    {
        fclose(file);
        return NULL;
    }
    size_t received = fread(buffer, 1, length, file);
    fclose(file);
    if (received != length)
    {
        json_doc_free(document);
        set_error(error, JSON_READ_ERROR_FILE_READ, "cannot read the file", received);
        return NULL;
    }
    return read_buffer(document, buffer, length, flags, error);
}
