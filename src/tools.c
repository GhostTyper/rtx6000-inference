#include "tools.h"

#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

typedef struct
{
    const char *text;
    size_t length;
    size_t position;
    json_mut_doc *document;
    RtxError *error;
} ToolParser;

bool rtx_tool_name_valid(const char *text, size_t length)
{
    if (!text || !length)
        return false;
    for (size_t i = 0; i < length;)
    {
        unsigned char first = (unsigned char)text[i++];
        if (first < 0x80)
        {
            if (first <= ' ' || first == 0x7f || strchr("{}:<()", first))
                return false;
            continue;
        }
        size_t rest = first < 0xe0 ? 1 : first < 0xf0 ? 2 : 3;
        if (first < 0xc2 || first > 0xf4 || rest > length - i)
            return false;
        unsigned char next = (unsigned char)text[i];
        if ((first == 0xe0 && next < 0xa0) || (first == 0xed && next >= 0xa0) || (first == 0xf0 && next < 0x90) ||
            (first == 0xf4 && next > 0x8f))
            return false;
        for (size_t j = 0; j < rest; ++j)
            if (((unsigned char)text[i++] & 0xc0) != 0x80)
                return false;
    }
    return true;
}

bool rtx_tool_text_valid(const char *text, size_t length)
{
    static const char *const markers[] = {"<|\"|>", "<|tool>", "<tool|>", "<|tool_call>", "<tool_call|>", "<|tool_response>",
        "<tool_response|>", "<|turn>", "<turn|>", "<|channel>", "<channel|>", "<|think|>", "<bos>", "<eos>"};
    while (length)
    {
        const char *start = memchr(text, '<', length);
        if (!start)
            break;
        length -= (size_t)(start - text);
        for (size_t i = 0; i < sizeof(markers) / sizeof(markers[0]); ++i)
        {
            size_t size = strlen(markers[i]);
            if (size <= length && !memcmp(start, markers[i], size))
                return false;
        }
        text = start + 1;
        --length;
    }
    return true;
}

bool rtx_tool_number(json_val *value, double *number, bool *integer)
{
    if (json_is_num(value))
    {
        if (number)
            *number = json_get_num(value);
        if (integer)
            *integer = json_is_int(value);
        return true;
    }
    if (!json_is_raw(value))
        return false;
    const char *raw = json_get_raw(value);
    size_t length = json_get_len(value);
    size_t position = length && raw[0] == '-' ? 1 : 0;
    if (position == length)
        return false;
    if (raw[position] == '0')
        ++position;
    else
    {
        if (raw[position] < '1' || raw[position] > '9')
            return false;
        while (position < length && raw[position] >= '0' && raw[position] <= '9')
            ++position;
    }
    bool integral = true;
    if (position < length && raw[position] == '.')
    {
        integral = false;
        size_t first = ++position;
        while (position < length && raw[position] >= '0' && raw[position] <= '9')
            ++position;
        if (position == first)
            return false;
    }
    if (position < length && (raw[position] == 'e' || raw[position] == 'E'))
    {
        integral = false;
        ++position;
        if (position < length && (raw[position] == '+' || raw[position] == '-'))
            ++position;
        size_t first = position;
        while (position < length && raw[position] >= '0' && raw[position] <= '9')
            ++position;
        if (position == first)
            return false;
    }
    if (position != length)
        return false;
    if (number)
    {
        char *copy = json_val_write(value, 0, NULL);
        if (!copy)
            return false;
        *number = strtod(copy, NULL);
        free(copy);
    }
    if (integer)
        *integer = integral;
    return true;
}

bool rtx_tool_float(double value, char text[64], size_t *length)
{
    json_mut_val number = {0};
    json_mut_set_real(&number, value);
    size_t count;
    char *shortest = json_mut_val_write(&number, 0, &count);
    if (!shortest)
        return false;
    size_t position = shortest[0] == '-' ? 1 : 0;
    bool negative = position != 0;
    char digits[32];
    size_t digit_count = 0;
    int point = 0;
    bool fraction = false;
    while (position < count && shortest[position] != 'e' && shortest[position] != 'E')
    {
        char c = shortest[position++];
        if (c == '.')
            fraction = true;
        else if (c >= '0' && c <= '9' && digit_count < sizeof(digits))
        {
            digits[digit_count++] = c;
            if (!fraction)
                ++point;
        }
        else
        {
            free(shortest);
            return false;
        }
    }
    if (position < count)
        point += (int)strtol(shortest + position + 1, NULL, 10);
    free(shortest);
    size_t first = 0;
    while (first < digit_count && digits[first] == '0')
        ++first;
    size_t written = negative ? 1 : 0;
    if (negative)
        text[0] = '-';
    if (first == digit_count)
    {
        memcpy(text + written, "0.0", 4);
        *length = written + 3;
        return true;
    }
    point -= (int)first;
    digit_count -= first;
    memmove(digits, digits + first, digit_count);
    while (digit_count > 1 && digits[digit_count - 1] == '0')
        --digit_count;
    int exponent = point - 1;
    if (exponent < -4 || exponent >= 16)
    {
        text[written++] = digits[0];
        if (digit_count > 1)
        {
            text[written++] = '.';
            memcpy(text + written, digits + 1, digit_count - 1);
            written += digit_count - 1;
        }
        int suffix = snprintf(text + written, 64 - written, "e%c%02d", exponent < 0 ? '-' : '+', exponent < 0 ? -exponent : exponent);
        if (suffix <= 0 || (size_t)suffix >= 64 - written)
            return false;
        written += (size_t)suffix;
    }
    else if (point <= 0)
    {
        text[written++] = '0';
        text[written++] = '.';
        for (int i = 0; i < -point; ++i)
            text[written++] = '0';
        memcpy(text + written, digits, digit_count);
        written += digit_count;
    }
    else
    {
        size_t before = (size_t)point < digit_count ? (size_t)point : digit_count;
        memcpy(text + written, digits, before);
        written += before;
        for (size_t i = before; i < (size_t)point; ++i)
            text[written++] = '0';
        text[written++] = '.';
        if (before < digit_count)
        {
            memcpy(text + written, digits + before, digit_count - before);
            written += digit_count - before;
        }
        else
            text[written++] = '0';
    }
    text[written] = '\0';
    *length = written;
    return true;
}

static bool tool_space(char c)
{
    return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\v' || c == '\f';
}

static void tool_skip(ToolParser *parser)
{
    while (parser->position < parser->length && tool_space(parser->text[parser->position]))
        ++parser->position;
}

static bool tool_take(ToolParser *parser, const char *text)
{
    size_t length = strlen(text);
    if (length > parser->length - parser->position || memcmp(parser->text + parser->position, text, length))
        return false;
    parser->position += length;
    return true;
}

static json_mut_val *tool_alloc(ToolParser *parser, json_mut_val *value)
{
    if (!value)
        rtx_error(parser->error, "Cannot allocate decoded tool calls");
    return value;
}

static bool tool_equal(const char *text, size_t length, const char *other)
{
    return length == strlen(other) && !strncasecmp(text, other, length);
}

static unsigned tool_type(const char *text, size_t length)
{
    while (length && tool_space(*text))
    { ++text; --length; }
    while (length && tool_space(text[length - 1]))
        --length;
    static const char *const names[] = {"null", "integer", "number", "boolean", "object", "array", "string"};
    for (unsigned i = 0; i < 7; ++i)
        if (tool_equal(text, length, names[i]))
            return 1u << i;
    static const char *const aliases[] = {"str", "text", "varchar", "char", "enum", "int", "int32", "int64", "uint", "uint32",
        "uint64", "long", "short", "unsigned", "float", "float32", "float64", "double", "bool", "dict", "arr", "list", "sequence"};
    for (size_t i = 0; i < sizeof(aliases) / sizeof(aliases[0]); ++i)
        if (tool_equal(text, length, aliases[i]))
            return 1u << (i < 5 ? 6 : i < 14 ? 1 : i < 18 ? 2 : i == 18 ? 3 : i == 19 ? 4 : 5);
    return 0;
}

static unsigned tool_types(json_val *schema, size_t depth)
{
    if (!json_is_obj(schema) || depth > 128)
        return 64;
    unsigned types = 0;
    json_val *type = json_obj_get(schema, "type");
    if (json_is_str(type))
        types |= tool_type(json_get_str(type), json_get_len(type));
    else if (json_is_arr(type))
    {
        size_t i;
        size_t count;
        json_val *member;
        json_arr_foreach(type, i, count, member)
            if (json_is_str(member))
                types |= tool_type(json_get_str(member), json_get_len(member));
    }
    json_val *enumeration = json_obj_get(schema, "enum");
    size_t i;
    size_t count;
    json_val *member;
    json_arr_foreach(enumeration, i, count, member)
    {
        bool integral;
        if (rtx_tool_number(member, NULL, &integral))
            types |= integral ? 2 : 4;
        else
            types |= json_is_null(member) ? 1 : json_is_bool(member) ? 8 : json_is_obj(member) ? 16 :
                json_is_arr(member) ? 32 : json_is_str(member) ? 64 : 0;
    }
    static const char *const unions[] = {"anyOf", "oneOf", "allOf"};
    for (size_t j = 0; j < 3; ++j)
        json_arr_foreach(json_obj_get(schema, unions[j]), i, count, member)
            types |= tool_types(member, depth + 1);
    /* Unknown explicit types still reach the reference decoder's JSON fallback. */
    return types ? types : type ? 0 : 64;
}

static bool tool_json_value(ToolParser *parser, json_val *value, size_t depth)
{
    if (depth > 128)
        return false;
    if (json_is_str(value))
        return rtx_tool_text_valid(json_get_str(value), json_get_len(value));
    if (json_is_raw(value))
    {
        double number;
        bool integral;
        if (!rtx_tool_number(value, &number, &integral))
        {
            rtx_error(parser->error, "Cannot read a tool JSON number");
            return false;
        }
        if (!integral)
            return isfinite(number);
    }
    size_t i;
    size_t count;
    json_val *item;
    json_arr_foreach(value, i, count, item)
        if (!tool_json_value(parser, item, depth + 1))
            return false;
    json_obj_iter iterator = json_obj_iter_with(value);
    json_val *key;
    while ((key = json_obj_iter_next(&iterator)))
    {
        const char *text = json_get_str(key);
        size_t length = json_get_len(key);
        json_val *child = json_obj_iter_get_val(key);
        if (!rtx_tool_text_valid(text, length) || json_obj_getn(value, text, length) != child || !tool_json_value(parser, child, depth + 1))
            return false;
    }
    return true;
}

static json_mut_val *tool_json(ToolParser *parser, const char *text, size_t length, size_t depth)
{
    json_doc *document = json_read(text, length, JSON_READ_BIGNUM_AS_RAW);
    if (!document)
        return NULL;
    json_mut_val *value = tool_json_value(parser, json_doc_get_root(document), depth) ?
        tool_alloc(parser, json_val_mut_copy(parser->document, json_doc_get_root(document))) : NULL;
    json_doc_free(document);
    return value;
}

static json_mut_val *tool_scalar(ToolParser *parser, const char *text, size_t length, json_val *schema, size_t depth)
{
    if (!rtx_tool_text_valid(text, length))
        return NULL;
    json_mut_val *original = tool_alloc(parser, json_mut_strncpy(parser->document, text, length));
    if (!original || !json_is_obj(schema))
        return original;
    unsigned types = tool_types(schema, 0);
    if ((types & 1) && tool_equal(text, length, "null"))
        return tool_alloc(parser, json_mut_null(parser->document));
    size_t start = 0;
    size_t end = length;
    while (start < end && tool_space(text[start]))
        ++start;
    while (end > start && tool_space(text[end - 1]))
        --end;
    if (types & 6)
    {
        char *number = malloc(end - start + 2);
        if (!number)
        {
            rtx_error(parser->error, "Cannot allocate tool number");
            return NULL;
        }
        size_t written = 0;
        bool integer = end > start;
        for (size_t i = start; i < end; ++i)
        {
            if (text[i] == '_' && i > start && i + 1 < end && text[i - 1] >= '0' && text[i - 1] <= '9' &&
                text[i + 1] >= '0' && text[i + 1] <= '9')
                continue;
            if (!(text[i] >= '0' && text[i] <= '9') && !(i == start && (text[i] == '+' || text[i] == '-')))
                integer = false;
            number[written++] = text[i];
        }
        number[written] = '\0';
        size_t digits = written && (number[0] == '-' || number[0] == '+') ? 1 : 0;
        if ((types & 2) && integer && written > digits)
        {
            size_t first = digits;
            while (first + 1 < written && number[first] == '0')
                ++first;
            bool negative = number[0] == '-' && !(written - first == 1 && number[first] == '0');
            size_t count = written - first;
            memmove(number + (negative ? 1 : 0), number + first, count);
            if (negative)
                number[0] = '-';
            number[count + (negative ? 1 : 0)] = '\0';
            json_mut_val *value = tool_alloc(parser, json_mut_rawcpy(parser->document, number));
            free(number);
            return value;
        }
        char *after;
        double value = strtod(number, &after);
        bool hexadecimal = strstr(number, "0x") || strstr(number, "0X");
        if ((types & 4) && written && after == number + written && isfinite(value) && !hexadecimal)
        {
            char formatted[512];
            int count;
            if (value == trunc(value))
                count = snprintf(formatted, sizeof(formatted), "%.0f", value == 0 ? 0.0 : value);
            else
            {
                size_t length;
                if (!rtx_tool_float(value, formatted, &length))
                {
                    free(number);
                    rtx_error(parser->error, "Cannot format a decoded tool number");
                    return NULL;
                }
                count = (int)length;
            }
            free(number);
            if (count <= 0 || (size_t)count >= sizeof(formatted))
                return original;
            return tool_alloc(parser, json_mut_rawcpy(parser->document, formatted));
        }
        free(number);
    }
    if (types & 8)
    {
        if (tool_equal(text + start, end - start, "true") || tool_equal(text + start, end - start, "1"))
            return tool_alloc(parser, json_mut_bool(parser->document, true));
        if (tool_equal(text + start, end - start, "false") || tool_equal(text + start, end - start, "0"))
            return tool_alloc(parser, json_mut_bool(parser->document, false));
    }
    if (types & 48)
    {
        json_mut_val *value = tool_json(parser, text, length, depth);
        if (value || (parser->error && parser->error->message[0]))
            return value;
    }
    if (types & 64)
        return original;
    json_mut_val *value = tool_json(parser, text, length, depth);
    return value || (parser->error && parser->error->message[0]) ? value : original;
}

static json_mut_val *tool_value(ToolParser *parser, json_val *schema, size_t depth);

static json_mut_val *tool_object(ToolParser *parser, json_val *schema, size_t depth)
{
    if (depth > 128 || !tool_take(parser, "{"))
        return NULL;
    json_mut_val *object = tool_alloc(parser, json_mut_obj(parser->document));
    if (!object)
        return NULL;
    tool_skip(parser);
    if (tool_take(parser, "}"))
        return object;
    for (;;)
    {
        tool_skip(parser);
        size_t start = parser->position;
        size_t end;
        bool quoted = tool_take(parser, "<|\"|>");
        if (quoted)
        {
            start = parser->position;
            while (parser->position < parser->length && !tool_take(parser, "<|\"|>"))
                ++parser->position;
            if (parser->position >= parser->length)
                return NULL;
            end = parser->position - 5;
            tool_skip(parser);
        }
        else
        {
            while (parser->position < parser->length && parser->text[parser->position] != ':')
            {
                char c = parser->text[parser->position++];
                if (c == '{' || c == '}' || c == '[' || c == ']' || c == ',' || c == '<')
                    return NULL;
            }
            end = parser->position;
            while (end > start && tool_space(parser->text[end - 1]))
                --end;
        }
        if ((!quoted && end == start) || !rtx_tool_text_valid(parser->text + start, end - start) || !tool_take(parser, ":"))
            return NULL;
        json_mut_val *key = tool_alloc(parser, json_mut_strncpy(parser->document, parser->text + start, end - start));
        if (!key || json_mut_obj_getn(object, parser->text + start, end - start))
            return NULL;
        json_val *properties = json_obj_get(schema, "properties");
        json_val *property = json_obj_getn(properties, parser->text + start, end - start);
        json_mut_val *value = tool_value(parser, property, depth + 1);
        if (!value)
            return NULL;
        if (!json_mut_obj_add(object, key, value))
        {
            rtx_error(parser->error, "Cannot append a decoded tool property");
            return NULL;
        }
        tool_skip(parser);
        if (tool_take(parser, "}"))
            return object;
        if (!tool_take(parser, ","))
            return NULL;
    }
}

static json_mut_val *tool_value(ToolParser *parser, json_val *schema, size_t depth)
{
    if (depth > 128)
        return NULL;
    tool_skip(parser);
    if (parser->position == parser->length)
        return NULL;
    if (parser->text[parser->position] == '{')
        return tool_object(parser, schema, depth);
    if (tool_take(parser, "["))
    {
        json_mut_val *array = tool_alloc(parser, json_mut_arr(parser->document));
        if (!array)
            return NULL;
        tool_skip(parser);
        if (tool_take(parser, "]"))
            return array;
        for (;;)
        {
            json_mut_val *value = tool_value(parser, json_obj_get(schema, "items"), depth + 1);
            if (!value)
                return NULL;
            if (!json_mut_arr_append(array, value))
            {
                rtx_error(parser->error, "Cannot append a decoded tool item");
                return NULL;
            }
            tool_skip(parser);
            if (tool_take(parser, "]"))
                return array;
            if (!tool_take(parser, ","))
                return NULL;
        }
    }
    size_t start = parser->position;
    size_t end;
    if (tool_take(parser, "<|\"|>"))
    {
        start = parser->position;
        while (parser->position < parser->length && !tool_take(parser, "<|\"|>"))
            ++parser->position;
        if (parser->position >= parser->length)
            return NULL;
        end = parser->position - 5;
    }
    else
    {
        while (parser->position < parser->length && parser->text[parser->position] != ',' &&
            parser->text[parser->position] != '}' && parser->text[parser->position] != ']')
        {
            char c = parser->text[parser->position++];
            if (c == '<' || c == '{' || c == '[')
                return NULL;
        }
        end = parser->position;
        while (end > start && tool_space(parser->text[end - 1]))
            --end;
        if (end == start)
            return NULL;
    }
    return tool_scalar(parser, parser->text + start, end - start, schema, depth);
}

json_mut_doc *rtx_tool_calls_parse(const char *text, size_t length, json_val *tools,
    char **content, size_t *content_length, RtxError *error)
{
    *content = NULL;
    *content_length = 0;
    ToolParser parser = {.text = text, .length = length, .document = json_mut_doc_new(NULL), .error = error};
    if (!parser.document)
    {
        rtx_error(error, "Cannot allocate decoded tool calls");
        return NULL;
    }
    char *visible = malloc(length + 1);
    if (!visible)
    {
        rtx_error(error, "Cannot allocate tool-call content");
        json_mut_doc_free(parser.document);
        return NULL;
    }
    json_mut_val *calls = tool_alloc(&parser, json_mut_arr(parser.document));
    if (!calls)
        goto malformed;
    json_mut_doc_set_root(parser.document, calls);
    size_t visible_length = 0;
    while (parser.position < length)
    {
        if (!tool_take(&parser, "<|tool_call>"))
        {
            if (length - parser.position >= 6 && (!memcmp(text + parser.position, "<|tool", 6) || !memcmp(text + parser.position, "<tool_", 6)))
                goto malformed;
            visible[visible_length++] = text[parser.position++];
            continue;
        }
        if (!tool_take(&parser, "call:"))
            goto malformed;
        size_t start = parser.position;
        while (parser.position < length && text[parser.position] != '{')
            ++parser.position;
        size_t name_length = parser.position - start;
        if (!rtx_tool_name_valid(text + start, name_length))
            goto malformed;
        json_val *schema = NULL;
        size_t i;
        size_t count;
        json_val *tool;
        json_arr_foreach(tools, i, count, tool)
        {
            json_val *function = json_obj_get(tool, "function");
            json_val *name = json_obj_get(function, "name");
            if (json_is_str(name) && json_get_len(name) == name_length && !memcmp(json_get_str(name), text + start, name_length))
            {
                schema = json_obj_get(function, "parameters");
                break;
            }
        }
        json_mut_val *arguments = tool_object(&parser, schema, 0);
        tool_skip(&parser);
        if (!arguments || !tool_take(&parser, "<tool_call|>"))
            goto malformed;
        size_t arguments_length;
        char *json = json_mut_val_write(arguments, 0, &arguments_length);
        if (!json)
        {
            rtx_error(error, "Cannot serialize decoded tool arguments");
            goto malformed;
        }
        json_mut_val *call = tool_alloc(&parser, json_mut_obj(parser.document));
        json_mut_val *function = tool_alloc(&parser, json_mut_obj(parser.document));
        bool success = call && function && json_mut_obj_add_str(parser.document, call, "type", "function") &&
            json_mut_obj_add_val(parser.document, call, "function", function) &&
            json_mut_obj_add_strncpy(parser.document, function, "name", text + start, name_length) &&
            json_mut_obj_add_strncpy(parser.document, function, "arguments", json, arguments_length) && json_mut_arr_append(calls, call);
        free(json);
        if (!success)
        {
            rtx_error(error, "Cannot allocate a decoded tool call");
            goto malformed;
        }
    }
    if (!json_mut_arr_size(calls))
        goto malformed;
    visible[visible_length] = '\0';
    *content = visible;
    *content_length = visible_length;
    return parser.document;
malformed:
    free(visible);
    json_mut_doc_free(parser.document);
    return NULL;
}
