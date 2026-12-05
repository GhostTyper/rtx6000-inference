#define _POSIX_C_SOURCE 200809L
#include "chat.h"
#include "tools.h"

#include <locale.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <wctype.h>

typedef struct
{
    char *data;
    size_t length;
    size_t capacity;
    locale_t locale;
    RtxByteSpan *spans;
    size_t span_count;
    size_t span_capacity;
    RtxByteSpan *literal_spans;
    size_t literal_count;
    size_t literal_capacity;
    RtxChatImage *images;
    size_t image_count;
    size_t image_capacity;
    bool retain;
} ChatBuffer;

static bool append_span(RtxByteSpan **list, size_t *count, size_t *capacity, size_t start, size_t end, RtxError *error)
{
    if (start == end)
        return true;
    if (*count && (*list)[*count - 1].end == start)
    {
        (*list)[*count - 1].end = end;
        return true;
    }
    if (*count == *capacity)
    {
        size_t next = *capacity ? *capacity * 2 : 8;
        size_t bytes;
        if (next < *capacity || !rtx_size_mul(next, sizeof(RtxByteSpan), &bytes))
        {
            rtx_error(error, "Chat token annotations are too large");
            return false;
        }
        RtxByteSpan *spans = realloc(*list, bytes);
        if (!spans)
        {
            rtx_error(error, "Cannot allocate chat token annotations");
            return false;
        }
        *list = spans;
        *capacity = next;
    }
    (*list)[(*count)++] = (RtxByteSpan){start, end};
    return true;
}

static bool retain(ChatBuffer *buffer, size_t start, RtxError *error)
{
    return !buffer->retain || append_span(&buffer->spans, &buffer->span_count, &buffer->span_capacity, start, buffer->length, error);
}

static bool append(ChatBuffer *buffer, const char *text, size_t length, RtxError *error)
{
    if (length > SIZE_MAX - buffer->length - 1)
    {
        rtx_error(error, "Chat prompt is too large");
        return false;
    }

    size_t needed = buffer->length + length + 1;
    if (needed > buffer->capacity)
    {
        size_t capacity = buffer->capacity ? buffer->capacity : 256;
        while (capacity < needed)
            capacity = capacity > SIZE_MAX / 2 ? needed : capacity * 2;

        char *data = realloc(buffer->data, capacity);
        if (!data)
        {
            rtx_error(error, "Cannot allocate chat prompt");
            return false;
        }
        buffer->data = data;
        buffer->capacity = capacity;
    }

    if (length)
        memcpy(buffer->data + buffer->length, text, length);
    buffer->length += length;
    buffer->data[buffer->length] = '\0';
    return true;
}

static size_t character(const unsigned char *text, size_t length, uint32_t *value)
{
    if (!length)
        return 0;

    unsigned char first = text[0];
    size_t width;
    uint32_t code;
    if (first < 0x80)
    {
        *value = first;
        return 1;
    }
    if (first >= 0xc2 && first <= 0xdf)
    {
        width = 2;
        code = first & 0x1f;
    }
    else if (first >= 0xe0 && first <= 0xef)
    {
        width = 3;
        code = first & 0x0f;
    }
    else if (first >= 0xf0 && first <= 0xf4)
    {
        width = 4;
        code = first & 0x07;
    }
    else
        return 0;

    if (length < width)
        return 0;
    for (size_t i = 1; i < width; ++i)
    {
        if ((text[i] & 0xc0) != 0x80)
            return 0;
        code = (code << 6) | (text[i] & 0x3f);
    }
    if ((width == 3 && code < 0x800) || (width == 4 && code < 0x10000) ||
        (code >= 0xd800 && code <= 0xdfff) || code > 0x10ffff)
        return 0;

    *value = code;
    return width;
}

static bool whitespace(uint32_t value)
{
    return (value >= 0x09 && value <= 0x0d) || (value >= 0x1c && value <= 0x20) ||
        value == 0x85 || value == 0xa0 || value == 0x1680 || (value >= 0x2000 && value <= 0x200a) ||
        value == 0x2028 || value == 0x2029 || value == 0x202f || value == 0x205f || value == 0x3000;
}

static bool trim(const char *text, size_t length, size_t *start, size_t *end)
{
    *start = length;
    *end = length;
    size_t position = 0;
    bool found = false;
    while (position < length)
    {
        uint32_t code;
        size_t width = character((const unsigned char *)text + position, length - position, &code);
        if (!width)
            return false;
        if (!whitespace(code))
        {
            if (!found)
                *start = position;
            *end = position + width;
            found = true;
        }
        position += width;
    }
    return true;
}

static const char *find_marker(const char *text, size_t length, const char *marker, size_t marker_length)
{
    if (length < marker_length)
        return NULL;
    for (size_t i = 0; i <= length - marker_length; ++i)
        if (text[i] == marker[0] && !memcmp(text + i, marker, marker_length))
            return text + i;
    return NULL;
}

static bool assistant_content(ChatBuffer *buffer, const char *text, size_t length, RtxError *error)
{
    size_t content_start = buffer->length;
    size_t position = 0;
    for (;;)
    {
        const char *close = find_marker(text + position, length - position, "<channel|>", 10);
        size_t part_length = close ? (size_t)(close - text) - position : length - position;
        const char *open = find_marker(text + position, part_length, "<|channel>", 10);
        size_t retained = open ? (size_t)(open - text) - position : part_length;
        if (!append(buffer, text + position, retained, error))
            return false;
        if (!close)
            break;
        position = (size_t)(close - text) + 10;
    }

    size_t start;
    size_t end;
    if (!trim(buffer->data + content_start, buffer->length - content_start, &start, &end))
    {
        rtx_error(error, "Chat content must contain valid UTF-8");
        return false;
    }
    memmove(buffer->data + content_start, buffer->data + content_start + start, end - start);
    buffer->length = content_start + end - start;
    buffer->data[buffer->length] = '\0';
    return true;
}

typedef struct
{
    json_val *key;
    json_val *value;
    size_t order;
    locale_t locale;
} ChatEntry;

static bool literal(ChatBuffer *buffer, const char *text, RtxError *error)
{
    return append(buffer, text, strlen(text), error);
}

static bool valid_text(const char *text, size_t length)
{
    size_t position = 0;
    while (position < length)
    {
        uint32_t code;
        size_t width = character((const unsigned char *)text + position, length - position, &code);
        if (!width)
            return false;
        position += width;
    }
    return true;
}

static bool string_value(ChatBuffer *buffer, json_val *value, RtxError *error)
{
    if (!json_is_str(value) || !valid_text(json_get_str(value), json_get_len(value)))
    {
        rtx_error(error, "Tool strings must contain valid UTF-8");
        return false;
    }
    return append(buffer, json_get_str(value), json_get_len(value), error);
}

static bool object_fields(json_val *object, const char *const *fields, size_t count, bool allow_extra)
{
    if (!json_is_obj(object) || (!allow_extra && json_obj_size(object) > count))
        return false;
    unsigned seen = 0;
    json_obj_iter iterator = json_obj_iter_with(object);
    json_val *key;
    while ((key = json_obj_iter_next(&iterator)))
    {
        size_t i = 0;
        while (i < count && !json_equals_str(key, fields[i]))
            ++i;
        if (i == count)
        {
            if (!allow_extra)
                return false;
            continue;
        }
        if (seen & (1u << i))
            return false;
        seen |= 1u << i;
    }
    return true;
}

static bool trimmed_text(ChatBuffer *buffer, json_val *value, RtxError *error)
{
    const char *text = json_get_str(value);
    size_t start;
    size_t end;
    if (!trim(text, json_get_len(value), &start, &end))
    {
        rtx_error(error, "Chat content must contain valid UTF-8");
        return false;
    }
    return append(buffer, text + start, end - start, error);
}

static json_val *text_part(json_val *part)
{
    static const char *const fields[] = {"type", "text"};
    json_val *text = json_obj_get(part, "text");
    return object_fields(part, fields, 2, false) && json_equals_str(json_obj_get(part, "type"), "text") && json_is_str(text) ? text : NULL;
}

static bool image_part(ChatBuffer *buffer, json_val *part, RtxError *error)
{
    static const char *const part_fields[] = {"type", "image_url"};
    static const char *const url_fields[] = {"url", "detail"};
    json_val *image = json_obj_get(part, "image_url");
    json_val *url = json_obj_get(image, "url");
    json_val *detail = json_obj_get(image, "detail");
    const char *url_text = json_get_str(url);
    size_t url_length = json_get_len(url);
    if (!object_fields(part, part_fields, 2, false) || !json_equals_str(json_obj_get(part, "type"), "image_url") ||
        !object_fields(image, url_fields, 2, false) || !url_text || !url_length || memchr(url_text, '\0', url_length) ||
        (detail && !json_equals_str(detail, "auto") && !json_equals_str(detail, "low") && !json_equals_str(detail, "high")))
    {
        rtx_error(error, "Image content requires type image_url and an image_url object with a URL and optional auto, low or high detail");
        return false;
    }
    if (buffer->image_count == buffer->image_capacity)
    {
        size_t capacity = buffer->image_capacity ? buffer->image_capacity * 2 : 4;
        size_t bytes;
        if (capacity < buffer->image_capacity || !rtx_size_mul(capacity, sizeof(RtxChatImage), &bytes))
        {
            rtx_error(error, "Chat image annotations are too large");
            return false;
        }
        RtxChatImage *images = realloc(buffer->images, bytes);
        if (!images)
        {
            rtx_error(error, "Cannot allocate chat image annotations");
            return false;
        }
        buffer->images = images;
        buffer->image_capacity = capacity;
    }
    size_t start = buffer->length;
    if (!literal(buffer, "<|image|>", error))
        return false;
    buffer->images[buffer->image_count++] = (RtxChatImage){{start, buffer->length}, url_text, url_length};
    return true;
}

static bool message_content(ChatBuffer *buffer, json_val *content, bool assistant, bool system, bool images, RtxError *error)
{
    if (json_is_str(content))
        return assistant ? assistant_content(buffer, json_get_str(content), json_get_len(content), error) :
            trimmed_text(buffer, content, error) && (!system || literal(buffer, " ", error));
    size_t i;
    size_t count;
    json_val *part;
    json_arr_foreach(content, i, count, part)
    {
        json_val *text = text_part(part);
        if (text)
        {
            if (!(assistant ? assistant_content(buffer, json_get_str(text), json_get_len(text), error) :
                trimmed_text(buffer, text, error) && (!system || literal(buffer, " ", error))))
                return false;
        }
        else if (images && json_equals_str(json_obj_get(part, "type"), "image_url"))
        {
            if (!image_part(buffer, part, error))
                return false;
        }
        else
        {
            rtx_error(error, "Chat content part %zu requires type text and a text string%s", i,
                images ? ", or type image_url and an image_url object" : "");
            return false;
        }
    }
    return true;
}

static bool tool_text(const char *text, size_t length, RtxError *error)
{
    if (rtx_tool_text_valid(text, length))
        return true;
    rtx_error(error, "Tool text cannot contain Gemma control markers");
    return false;
}

static bool tool_string(ChatBuffer *buffer, json_val *value, RtxError *error)
{
    return json_is_str(value) && tool_text(json_get_str(value), json_get_len(value), error) && string_value(buffer, value, error);
}

static int entry_compare(const void *a, const void *b)
{
    const ChatEntry *left = a;
    const ChatEntry *right = b;
    size_t i = 0;
    size_t j = 0;
    size_t left_length = json_get_len(left->key);
    size_t right_length = json_get_len(right->key);
    const unsigned char *left_text = (const unsigned char *)json_get_str(left->key);
    const unsigned char *right_text = (const unsigned char *)json_get_str(right->key);
    while (i < left_length && j < right_length)
    {
        uint32_t x;
        uint32_t y;
        size_t x_width = character(left_text + i, left_length - i, &x);
        size_t y_width = character(right_text + j, right_length - j, &y);
        if (!x_width || !y_width)
            break;
        x = (uint32_t)towlower_l((wint_t)x, left->locale);
        y = (uint32_t)towlower_l((wint_t)y, left->locale);
        if (x != y)
            return x < y ? -1 : 1;
        i += x_width;
        j += y_width;
    }
    if (i < left_length || j < right_length)
        return i < left_length ? 1 : -1;
    return left->order < right->order ? -1 : left->order > right->order;
}

static int exact_entry_compare(const void *a, const void *b)
{
    const ChatEntry *left = a;
    const ChatEntry *right = b;
    size_t left_length = json_get_len(left->key);
    size_t right_length = json_get_len(right->key);
    size_t common = left_length < right_length ? left_length : right_length;
    int comparison = memcmp(json_get_str(left->key), json_get_str(right->key), common);
    return comparison ? comparison : left_length < right_length ? -1 : left_length > right_length;
}

static ChatEntry *entries(ChatBuffer *buffer, json_val *object, bool distinct, size_t *count, RtxError *error)
{
    *count = json_obj_size(object);
    if (*count > SIZE_MAX / sizeof(ChatEntry))
        return NULL;
    ChatEntry *result = malloc((*count ? *count : 1) * sizeof(ChatEntry));
    if (!result)
    {
        rtx_error(error, "Cannot allocate sorted tool fields");
        return NULL;
    }
    json_obj_iter iterator = json_obj_iter_with(object);
    json_val *key;
    size_t index = 0;
    while ((key = json_obj_iter_next(&iterator)))
    {
        json_val *value = json_obj_iter_get_val(key);
        const char *text = json_get_str(key);
        size_t length = json_get_len(key);
        if (!valid_text(text, length))
        {
            free(result);
            rtx_error(error, "Tool keys must contain valid UTF-8");
            return NULL;
        }
        result[index] = (ChatEntry){key, value, index, buffer->locale};
        ++index;
    }
    if (distinct)
    {
        qsort(result, *count, sizeof(ChatEntry), exact_entry_compare);
        for (size_t i = 1; i < *count; ++i)
            if (exact_entry_compare(result + i - 1, result + i) == 0)
            {
                free(result);
                rtx_error(error, "Tool arguments require distinct object keys");
                return NULL;
            }
    }
    qsort(result, *count, sizeof(ChatEntry), entry_compare);
    return result;
}

static bool quoted_value(ChatBuffer *buffer, json_val *value, bool schema, RtxError *error)
{
    return literal(buffer, "<|\"|>", error) && (schema ? string_value(buffer, value, error) : tool_string(buffer, value, error)) &&
        literal(buffer, "<|\"|>", error);
}

static bool tool_key(ChatBuffer *buffer, json_val *value, bool schema, RtxError *error)
{
    if (schema)
        return quoted_value(buffer, value, true, error);
    const char *text = json_get_str(value);
    size_t length = json_get_len(value);
    size_t start;
    size_t end;
    if (!trim(text, length, &start, &end))
    {
        rtx_error(error, "Tool keys must contain valid UTF-8");
        return false;
    }
    bool quoted = !length || start != 0 || end != length || strcspn(text, "{}[],:<") < length || memchr(text, '\0', length);
    return quoted ? quoted_value(buffer, value, false, error) : tool_string(buffer, value, error);
}

static bool argument(ChatBuffer *buffer, json_val *value, bool schema, size_t depth, RtxError *error)
{
    if (depth > 128)
    {
        rtx_error(error, "Tool values exceed 128 nested containers");
        return false;
    }
    if (!value || json_is_null(value))
        return literal(buffer, "null", error);
    if (json_is_str(value))
        return quoted_value(buffer, value, schema, error);
    if (json_is_bool(value))
        return literal(buffer, json_get_bool(value) ? "true" : "false", error);
    if (json_is_arr(value))
    {
        if (!literal(buffer, "[", error))
            return false;
        size_t index;
        size_t count;
        json_val *item;
        json_arr_foreach(value, index, count, item)
            if ((index && !literal(buffer, ",", error)) || !argument(buffer, item, schema, depth + 1, error))
                return false;
        return literal(buffer, "]", error);
    }
    if (json_is_obj(value))
    {
        size_t count;
        ChatEntry *fields = entries(buffer, value, !schema, &count, error);
        if (!fields)
            return false;
        bool success = literal(buffer, "{", error);
        for (size_t i = 0; success && i < count; ++i)
            success = (!i || literal(buffer, ",", error)) && tool_key(buffer, fields[i].key, schema, error) &&
                literal(buffer, ":", error) && argument(buffer, fields[i].value, schema, depth + 1, error);
        free(fields);
        return success && literal(buffer, "}", error);
    }
    if (json_is_real(value))
    {
        char text[64];
        size_t length;
        if (!rtx_tool_float(json_get_real(value), text, &length))
        {
            rtx_error(error, "Cannot format tool floating-point value");
            return false;
        }
        return append(buffer, text, length, error);
    }
    if (json_is_raw(value))
    {
        double number;
        bool integral;
        if (!rtx_tool_number(value, &number, &integral))
        {
            rtx_error(error, "Cannot read tool number");
            return false;
        }
        if (!integral && !isfinite(number))
            return literal(buffer, number < 0 ? "-inf" : "inf", error);
    }
    size_t length;
    char *json = json_val_write(value, 0, &length);
    if (!json)
    {
        rtx_error(error, "Cannot format tool number");
        return false;
    }
    bool success = append(buffer, json, length, error);
    free(json);
    return success;
}

static bool truthy(json_val *value)
{
    return value && !json_is_null(value) && (!json_is_str(value) || json_get_len(value)) &&
        (!json_is_arr(value) || json_arr_size(value)) && (!json_is_obj(value) || json_obj_size(value)) &&
        (!json_is_bool(value) || json_get_bool(value)) && (!json_is_num(value) || json_get_num(value) != 0);
}

static bool upper_type(ChatBuffer *buffer, json_val *value, RtxError *error)
{
    if (!value)
        return true;
    if (json_is_arr(value))
    {
        if (!literal(buffer, "[", error))
            return false;
        size_t i;
        size_t count;
        json_val *item;
        json_arr_foreach(value, i, count, item)
            if (!json_is_str(item) || (i && !literal(buffer, ", ", error)) || !literal(buffer, "'", error) ||
                !upper_type(buffer, item, error) || !literal(buffer, "'", error))
                return false;
        return literal(buffer, "]", error);
    }
    if (!json_is_str(value))
    {
        rtx_error(error, "Schema type must be a string or an array of strings");
        return false;
    }
    const unsigned char *text = (const unsigned char *)json_get_str(value);
    size_t length = json_get_len(value);
    for (size_t i = 0; i < length;)
    {
        uint32_t code;
        size_t width = character(text + i, length - i, &code);
        if (!width)
            return false;
        code = (uint32_t)towupper_l((wint_t)code, buffer->locale);
        unsigned char bytes[4];
        size_t count;
        if (code < 0x80)
        { bytes[0] = (unsigned char)code; count = 1; }
        else if (code < 0x800)
        { bytes[0] = 0xc0 | (code >> 6); bytes[1] = 0x80 | (code & 63); count = 2; }
        else if (code < 0x10000)
        { bytes[0] = 0xe0 | (code >> 12); bytes[1] = 0x80 | ((code >> 6) & 63); bytes[2] = 0x80 | (code & 63); count = 3; }
        else
        { bytes[0] = 0xf0 | (code >> 18); bytes[1] = 0x80 | ((code >> 12) & 63); bytes[2] = 0x80 | ((code >> 6) & 63); bytes[3] = 0x80 | (code & 63); count = 4; }
        if (!append(buffer, (const char *)bytes, count, error))
            return false;
        i += width;
    }
    return true;
}

static bool type_is(json_val *value, const char *type)
{
    if (!json_is_str(value) || json_get_len(value) != strlen(type))
        return false;
    const char *text = json_get_str(value);
    for (size_t i = 0; type[i]; ++i)
        if ((text[i] >= 'a' && text[i] <= 'z' ? text[i] - 32 : text[i]) != type[i])
            return false;
    return true;
}

static bool required_list(ChatBuffer *buffer, json_val *value, RtxError *error)
{
    if (!json_is_arr(value))
    {
        rtx_error(error, "Schema required must be an array");
        return false;
    }
    return argument(buffer, value, true, 0, error);
}

static bool parameters(ChatBuffer *buffer, json_val *properties, bool filter, size_t depth, RtxError *error)
{
    if (!json_is_obj(properties) || depth > 128)
    {
        rtx_error(error, "Schema properties must be an object with at most 128 nested containers");
        return false;
    }
    size_t count;
    ChatEntry *fields = entries(buffer, properties, false, &count, error);
    if (!fields)
        return false;
    bool success = true;
    bool first = true;
    for (size_t i = 0; success && i < count; ++i)
    {
        json_val *key = fields[i].key;
        json_val *value = fields[i].value;
        if (filter && (json_equals_str(key, "description") || json_equals_str(key, "type") ||
            json_equals_str(key, "properties") || json_equals_str(key, "required") || json_equals_str(key, "nullable")))
            continue;
        success = (first || literal(buffer, ",", error)) && string_value(buffer, key, error) && literal(buffer, ":{", error);
        first = false;
        bool comma = false;
        json_val *description = json_obj_get(value, "description");
        if (success && truthy(description))
        {
            success = literal(buffer, "description:", error) && argument(buffer, description, true, depth + 1, error);
            comma = true;
        }
        json_val *type = json_obj_get(value, "type");
        json_val *enumeration = json_obj_get(value, "enum");
        if (success && type_is(type, "STRING") && truthy(enumeration))
        {
            success = (!comma || literal(buffer, ",", error)) && literal(buffer, "enum:", error) &&
                argument(buffer, enumeration, true, depth + 1, error);
            comma = true;
        }
        json_val *items = json_obj_get(value, "items");
        if (success && type_is(type, "ARRAY") && json_is_obj(items) && truthy(items))
        {
            success = (!comma || literal(buffer, ",", error)) && literal(buffer, "items:{", error);
            comma = true;
            size_t item_count;
            ChatEntry *item_fields = entries(buffer, items, false, &item_count, error);
            if (!item_fields)
                success = false;
            bool first_item = true;
            for (size_t j = 0; success && j < item_count; ++j)
            {
                json_val *item_key = item_fields[j].key;
                json_val *item = item_fields[j].value;
                if (json_is_null(item))
                    continue;
                success = (first_item || literal(buffer, ",", error)) && string_value(buffer, item_key, error) && literal(buffer, ":", error);
                first_item = false;
                if (json_equals_str(item_key, "properties"))
                    success = success && literal(buffer, "{", error) &&
                        (!json_is_obj(item) || parameters(buffer, item, false, depth + 1, error)) && literal(buffer, "}", error);
                else if (json_equals_str(item_key, "required"))
                    success = success && required_list(buffer, item, error);
                else if (json_equals_str(item_key, "type"))
                {
                    if (json_is_arr(item))
                    {
                        success = success && literal(buffer, "[", error);
                        size_t k;
                        size_t types;
                        json_val *member;
                        json_arr_foreach(item, k, types, member)
                            success = success && (!k || literal(buffer, ",", error)) && literal(buffer, "<|\"|>", error) &&
                                upper_type(buffer, member, error) && literal(buffer, "<|\"|>", error);
                        success = success && literal(buffer, "]", error);
                    }
                    else
                        success = success && literal(buffer, "<|\"|>", error) && upper_type(buffer, item, error) && literal(buffer, "<|\"|>", error);
                }
                else
                    success = success && argument(buffer, item, true, depth + 1, error);
            }
            free(item_fields);
            success = success && literal(buffer, "}", error);
        }
        if (success && truthy(json_obj_get(value, "nullable")))
        {
            success = (!comma || literal(buffer, ",", error)) && literal(buffer, "nullable:true", error);
            comma = true;
        }
        if (success && type_is(type, "OBJECT"))
        {
            json_val *nested = json_obj_get(value, "properties");
            success = (!comma || literal(buffer, ",", error)) && literal(buffer, "properties:{", error) &&
                parameters(buffer, json_is_obj(nested) ? nested : value, !json_is_obj(nested), depth + 1, error) && literal(buffer, "}", error);
            comma = true;
            json_val *required = json_obj_get(value, "required");
            if (success && truthy(required))
                success = literal(buffer, ",required:", error) && required_list(buffer, required, error);
        }
        success = success && (!comma || literal(buffer, ",", error)) && literal(buffer, "type:<|\"|>", error) &&
            upper_type(buffer, type, error) && literal(buffer, "<|\"|>}", error);
    }
    free(fields);
    return success;
}

static int name_compare(const void *a, const void *b)
{
    return strcmp(*(const char *const *)a, *(const char *const *)b);
}

static bool declaration_fields(json_val *tools, RtxError *error)
{
    size_t size = json_arr_size(tools);
    if (!size)
        return true;
    size_t bytes;
    if (!rtx_size_mul(size, sizeof(const char *), &bytes))
    {
        rtx_error(error, "Function tool definitions are too large");
        return false;
    }
    const char **names = malloc(bytes);
    if (!names)
    {
        rtx_error(error, "Cannot allocate function tool names");
        return false;
    }
    size_t i;
    size_t count;
    json_val *tool;
    json_arr_foreach(tools, i, count, tool)
    {
        static const char *const tool_fields[] = {"type", "function"};
        static const char *const function_fields[] = {"name", "description", "parameters"};
        json_val *function = json_obj_get(tool, "function");
        json_val *name = json_obj_get(function, "name");
        json_val *description = json_obj_get(function, "description");
        if (!object_fields(tool, tool_fields, 2, true) || !json_equals_str(json_obj_get(tool, "type"), "function") ||
            !object_fields(function, function_fields, 3, true) || !rtx_tool_name_valid(json_get_str(name), json_get_len(name)) ||
            (description && !json_is_null(description) && !json_is_str(description)))
        {
            rtx_error(error, "tools[%zu] requires a valid function definition with distinct OpenAI function fields", i);
            goto fail;
        }
        names[i] = json_get_str(name);
    }
    qsort(names, size, sizeof(const char *), name_compare);
    for (size_t j = 1; j < size; ++j)
        if (!strcmp(names[j - 1], names[j]))
        {
            rtx_error(error, "Function tool names must be distinct");
            goto fail;
        }
    free(names);
    return true;
fail:
    free(names);
    return false;
}

static bool declarations(ChatBuffer *buffer, json_val *tools, RtxError *error)
{
    if (!declaration_fields(tools, error))
        return false;
    size_t i;
    size_t count;
    json_val *tool;
    json_arr_foreach(tools, i, count, tool)
    {
        json_val *function = json_obj_get(tool, "function");
        json_val *name = json_obj_get(function, "name");
        json_val *description = json_obj_get(function, "description");
        if (!literal(buffer, "<|tool>declaration:", error) || !string_value(buffer, name, error) ||
            !literal(buffer, "{description:<|\"|>", error) ||
            !(json_is_str(description) ? string_value(buffer, description, error) : literal(buffer, "None", error)) ||
            !literal(buffer, "<|\"|>", error))
            return false;
        json_val *params = json_obj_get(function, "parameters");
        if (params && !json_is_obj(params) && !json_is_null(params))
        {
            rtx_error(error, "Function parameters must be a JSON Schema object");
            return false;
        }
        if (truthy(params))
        {
            if (!literal(buffer, ",parameters:{", error))
                return false;
            json_val *properties = json_obj_get(params, "properties");
            bool has_properties = truthy(properties);
            if (has_properties && (!literal(buffer, "properties:{", error) ||
                !parameters(buffer, properties, false, 0, error) || !literal(buffer, "}", error)))
                return false;
            json_val *required = json_obj_get(params, "required");
            bool has_required = truthy(required);
            if (has_required && ((has_properties && !literal(buffer, ",", error)) ||
                !literal(buffer, "required:", error) || !required_list(buffer, required, error)))
                return false;
            json_val *type = json_obj_get(params, "type");
            if (truthy(type) && (((has_properties || has_required) && !literal(buffer, ",", error)) ||
                !literal(buffer, "type:<|\"|>", error) || !upper_type(buffer, type, error) || !literal(buffer, "<|\"|>", error)))
                return false;
            if (!literal(buffer, "}", error))
                return false;
        }
        /* The reference API retains only declared function metadata; BFCL's response extension is ignored. */
        if (!literal(buffer, "}<tool|>", error))
            return false;
    }
    return true;
}

bool rtx_chat_validate_tools(json_val *tools, RtxError *error)
{
    if (!json_is_arr(tools))
    {
        rtx_error(error, "tools must be an array of function definitions");
        return false;
    }
    ChatBuffer buffer = {.locale = newlocale(LC_CTYPE_MASK, "C.UTF-8", (locale_t)0)};
    if (!buffer.locale)
    {
        rtx_error(error, "Cannot initialize UTF-8 schema ordering");
        return false;
    }
    bool valid = declarations(&buffer, tools, error);
    freelocale(buffer.locale);
    free(buffer.data);
    return valid;
}

static bool message_fields(json_val *message, size_t index, bool native, RtxError *error)
{
    static const char *const fields[] = {"role", "content", "tool_calls", "tool_call_id", "reasoning", "reasoning_content",
        "refusal", "annotations", "audio", "function_call", "native_parts"};
    bool seen[11] = {0};
    if (!json_is_obj(message))
        goto invalid;
    bool assistant = json_equals_str(json_obj_get(message, "role"), "assistant");
    bool tool = json_equals_str(json_obj_get(message, "role"), "tool");
    json_obj_iter iterator = json_obj_iter_with(message);
    json_val *key;
    while ((key = json_obj_iter_next(&iterator)))
    {
        size_t i = 0;
        while (i < 11 && !json_equals_str(key, fields[i]))
            ++i;
        if (i == 11 || seen[i] || (i == 10 && (!assistant || !native || !json_is_arr(json_obj_iter_get_val(key)))) ||
            (i >= 6 && i < 10 && (!assistant || !json_is_null(json_obj_iter_get_val(key)))) ||
            ((i == 2 || i == 4 || i == 5) && !assistant) || (i == 3 && !tool))
            goto invalid;
        seen[i] = true;
    }
    json_val *role = json_obj_get(message, "role");
    json_val *content = json_obj_get(message, "content");
    if (!json_is_str(role) || (!json_is_str(content) && !json_arr_size(content) && !(assistant && (!content || json_is_null(content)))))
        goto invalid;
    if (tool)
    {
        json_val *id = json_obj_get(message, "tool_call_id");
        const char *text = json_get_str(id);
        size_t length = json_get_len(id);
        if (!text || !length || memchr(text, '\0', length))
            goto invalid;
    }
    if (assistant)
    {
        json_val *calls = json_obj_get(message, "tool_calls");
        json_val *reasoning = json_obj_get(message, "reasoning");
        json_val *legacy = json_obj_get(message, "reasoning_content");
        if ((calls && !json_is_arr(calls) && !json_is_null(calls)) ||
            (reasoning && !json_is_str(reasoning) && !json_is_null(reasoning)) ||
            (legacy && !json_is_str(legacy) && !json_is_null(legacy)))
            goto invalid;
    }
    return true;
invalid:
    rtx_error(error, "messages[%zu] contains unsupported, duplicate or invalid fields", index);
    return false;
}

static bool call_arguments(json_val *call, json_doc **document, json_val **args, RtxError *error)
{
    static const char *const call_fields[] = {"id", "type", "function"};
    static const char *const function_fields[] = {"name", "arguments"};
    *document = NULL;
    json_val *function = json_obj_get(call, "function");
    json_val *id = json_obj_get(call, "id");
    json_val *name = json_obj_get(function, "name");
    const char *id_text = json_get_str(id);
    size_t id_length = json_get_len(id);
    if (!object_fields(call, call_fields, 3, true) || !json_equals_str(json_obj_get(call, "type"), "function") ||
        !id_text || !id_length || memchr(id_text, '\0', id_length) || !object_fields(function, function_fields, 2, true) ||
        !rtx_tool_name_valid(json_get_str(name), json_get_len(name)))
        goto invalid;
    *args = json_obj_get(function, "arguments");
    if (json_is_str(*args) && json_get_len(*args))
    {
        *document = json_read(json_get_str(*args), json_get_len(*args), JSON_READ_BIGNUM_AS_RAW);
        if (!*document)
            goto invalid;
        *args = json_doc_get_root(*document);
    }
    if (*args && !json_is_obj(*args) && !json_is_null(*args) && !(json_is_str(*args) && !json_get_len(*args)))
        goto invalid;
    return true;
invalid:
    json_doc_free(*document);
    *document = NULL;
    rtx_error(error, "Assistant tool calls require distinct function fields, a valid function name and call ID, and arguments containing a JSON object");
    return false;
}

typedef struct
{
    const char *id;
    const char *name;
    size_t call_index;
    json_val *response;
    size_t response_slot;
} ChatCall;

static int call_id_compare(const void *a, const void *b)
{
    return strcmp(((const ChatCall *)a)->id, ((const ChatCall *)b)->id);
}

static int call_name_compare(const void *a, const void *b)
{
    const ChatCall *left = a;
    const ChatCall *right = b;
    int name = strcmp(left->name, right->name);
    return name ? name : left->call_index < right->call_index ? -1 : left->call_index > right->call_index;
}

static int response_slot_compare(const void *a, const void *b)
{
    const ChatCall *left = a;
    const ChatCall *right = b;
    return left->response_slot < right->response_slot ? -1 : left->response_slot > right->response_slot;
}

static int slot_index_compare(const void *a, const void *b)
{
    size_t left = *(const size_t *)a;
    size_t right = *(const size_t *)b;
    return left < right ? -1 : left > right;
}

static bool tool_response(ChatBuffer *buffer, json_val *content, const char *name, RtxError *error)
{
    if (!literal(buffer, "<|tool_response>response:", error) || !literal(buffer, name, error) || !literal(buffer, "{value:<|\"|>", error))
        return false;
    size_t start = buffer->length;
    if (json_is_str(content))
    {
        if (!string_value(buffer, content, error))
            return false;
    }
    else
    {
        size_t i;
        size_t count;
        json_val *part;
        json_arr_foreach(content, i, count, part)
        {
            json_val *text = text_part(part);
            if (!text)
            {
                rtx_error(error, "Tool response content part %zu requires type text and a text string", i);
                return false;
            }
            if (!string_value(buffer, text, error))
                return false;
        }
    }
    return tool_text(buffer->data + start, buffer->length - start, error) && literal(buffer, "<|\"|>}<tool_response|>", error);
}

static bool native_text(ChatBuffer *buffer, json_val *part, bool include_reasoning, RtxError *error)
{
    if (!json_is_arr(part))
    {
        rtx_error(error, "Native assistant history fragments must contain text strings or reasoning events");
        return false;
    }
    bool thought = false;
    uint64_t block = 0;
    for (size_t i = 0; i < json_arr_size(part); ++i)
    {
        json_val *piece = json_arr_get(part, i);
        json_val *text = json_obj_get(piece, "text");
        json_val *block_id = json_obj_get(piece, "block");
        bool reasoning = json_is_uint(block_id) && json_is_str(text) && json_equals_str(json_obj_get(piece, "type"), "reasoning");
        if (reasoning && !include_reasoning)
            continue;
        if (thought && (!reasoning || block != json_get_uint(block_id)))
        {
            if (!literal(buffer, "<channel|>", error))
                return false;
            thought = false;
        }
        if (reasoning && !thought)
        {
            if (!literal(buffer, "<|channel>thought\n", error))
                return false;
            thought = true;
            block = json_get_uint(block_id);
        }
        size_t start = buffer->length;
        if (!string_value(buffer, reasoning ? text : piece, error) ||
            !append_span(&buffer->literal_spans, &buffer->literal_count, &buffer->literal_capacity, start, buffer->length, error))
            return false;
    }
    return !thought || literal(buffer, "<channel|>", error);
}

static bool tool_history(ChatBuffer *buffer, json_val *messages, json_val *calls, json_val *native_parts, bool include_reasoning, size_t *next, RtxError *error)
{
    size_t count = json_arr_size(calls);
    if (native_parts && json_arr_size(native_parts) != count + 1)
    {
        rtx_error(error, "Native assistant history requires one text fragment between each tool call and at both ends");
        return false;
    }
    if (!count)
        return !native_parts || native_text(buffer, json_arr_get(native_parts, 0), include_reasoning, error);
    size_t bytes;
    if (!rtx_size_mul(count, sizeof(ChatCall), &bytes))
    {
        rtx_error(error, "Assistant tool calls are too large");
        return false;
    }
    ChatCall *history = malloc(bytes);
    if (!history)
    {
        rtx_error(error, "Cannot allocate assistant tool history");
        return false;
    }
    size_t *slots = NULL;
    size_t j;
    size_t size;
    json_val *call;
    json_arr_foreach(calls, j, size, call)
    {
        if (native_parts && !native_text(buffer, json_arr_get(native_parts, j), include_reasoning, error))
            goto fail;
        size_t tool_start = buffer->length;
        json_doc *document;
        json_val *args;
        if (!call_arguments(call, &document, &args, error))
            goto fail;
        const char *name = json_get_str(json_obj_get(json_obj_get(call, "function"), "name"));
        history[j] = (ChatCall){json_get_str(json_obj_get(call, "id")), name, j, NULL, 0};
        bool success = literal(buffer, "<|tool_call>call:", error) && literal(buffer, name, error) &&
            (json_is_obj(args) ? argument(buffer, args, false, 0, error) : literal(buffer, "{}", error));
        json_doc_free(document);
        if (!success || !literal(buffer, "<tool_call|>", error) || (native_parts && !retain(buffer, tool_start, error)))
            goto fail;
    }
    if (native_parts && !native_text(buffer, json_arr_get(native_parts, count), include_reasoning, error))
        goto fail;
    qsort(history, count, sizeof(ChatCall), call_id_compare);
    for (size_t i = 1; i < count; ++i)
        if (call_id_compare(history + i - 1, history + i) == 0)
        {
            rtx_error(error, "Assistant tool call IDs must be distinct within a message");
            goto fail;
        }
    size_t first_response = *next;
    json_val *response;
    while (json_equals_str(json_obj_get((response = json_arr_get(messages, *next)), "role"), "tool"))
    {
        ChatCall key = {.id = json_get_str(json_obj_get(response, "tool_call_id"))};
        ChatCall *match = bsearch(&key, history, count, sizeof(ChatCall), call_id_compare);
        if (!match || match->response)
        {
            rtx_error(error, "messages[%zu].tool_call_id requires a distinct preceding assistant call", *next);
            goto fail;
        }
        match->response = response;
        match->response_slot = *next;
        ++*next;
    }
    size_t responses = *next - first_response;
    if (!responses && *next == json_arr_size(messages))
    {
        free(history);
        return true;
    }
    if (responses != count)
    {
        rtx_error(error, "Assistant tool calls require exactly one result per call ID before continuing");
        goto fail;
    }
    qsort(history, count, sizeof(ChatCall), call_name_compare);
    for (size_t i = 0, end; i < count; i = end)
    {
        end = i + 1;
        while (end < count && !strcmp(history[i].name, history[end].name))
            ++end;
        if (end - i == 1)
            continue;
        /* Gemma responses carry the function name only. Associate repeated names in call order. */
        if (!slots && !(slots = malloc(count * sizeof(size_t))))
        {
            rtx_error(error, "Cannot allocate assistant tool result order");
            goto fail;
        }
        for (size_t k = i; k < end; ++k)
            slots[k - i] = history[k].response_slot;
        qsort(slots, end - i, sizeof(size_t), slot_index_compare);
        for (size_t k = i; k < end; ++k)
            history[k].response_slot = slots[k - i];
    }
    qsort(history, count, sizeof(ChatCall), response_slot_compare);
    size_t response_start = buffer->length;
    for (size_t i = 0; i < count; ++i)
        if (!tool_response(buffer, json_obj_get(history[i].response, "content"), history[i].name, error))
            goto fail;
    if (native_parts && !retain(buffer, response_start, error))
        goto fail;
    free(slots);
    free(history);
    return true;
fail:
    free(slots);
    free(history);
    return false;
}

static bool render_multimodal(json_val *messages, json_val *tools, bool enable_thinking,
    char **prompt, size_t *length, RtxByteSpan **spans, size_t *span_count, RtxChatImage **images, size_t *image_count,
    RtxByteSpan **literal_spans, size_t *literal_count, size_t *start_prefix_bytes, size_t *last_user_bytes, RtxError *error)
{
    static const char empty_thought[] = "<|channel>thought\n<channel|>";
    if (spans)
        *spans = NULL;
    if (span_count)
        *span_count = 0;
    if (images)
        *images = NULL;
    if (image_count)
        *image_count = 0;
    if (literal_spans)
        *literal_spans = NULL;
    if (literal_count)
        *literal_count = 0;
    if (start_prefix_bytes)
        *start_prefix_bytes = 0;
    if (last_user_bytes)
        *last_user_bytes = 0;
    if (!prompt || !length)
    {
        rtx_error(error, "Chat output pointers are required");
        return false;
    }
    *prompt = NULL;
    *length = 0;
    if ((spans == NULL) != (span_count == NULL) || (images == NULL) != (image_count == NULL) || (literal_spans == NULL) != (literal_count == NULL))
    {
        rtx_error(error, "Chat provenance and image annotations require both output pointers for each");
        return false;
    }
    if (!json_is_arr(messages) || (tools && !json_is_null(tools) && !json_is_arr(tools)))
    {
        rtx_error(error, "messages and tools must be arrays");
        return false;
    }
    ChatBuffer buffer = {.locale = newlocale(LC_CTYPE_MASK, "C.UTF-8", (locale_t)0), .retain = spans != NULL};
    if (!buffer.locale)
    {
        rtx_error(error, "Cannot initialize UTF-8 schema ordering");
        return false;
    }
    size_t count = json_arr_size(messages);
    size_t last_user = SIZE_MAX;
    for (size_t i = 0; i < count; ++i)
    {
        json_val *message = json_arr_get(messages, i);
        if (!message_fields(message, i, literal_spans != NULL, error))
            goto fail;
        json_val *role = json_obj_get(message, "role");
        if (json_equals_str(role, "user"))
            last_user = i;
        else if (!json_equals_str(role, "assistant") && !json_equals_str(role, "tool") &&
            !(i == 0 && (json_equals_str(role, "system") || json_equals_str(role, "developer"))))
        {
            rtx_error(error, "messages[%zu] has an unsupported role; system/developer is allowed only first", i);
            goto fail;
        }
    }
    if (!literal(&buffer, "<bos>", error))
        goto fail;
    json_val *first = json_arr_get(messages, 0);
    bool system = json_equals_str(json_obj_get(first, "role"), "system") || json_equals_str(json_obj_get(first, "role"), "developer");
    size_t prefix_bytes = 0;
    if (enable_thinking || json_arr_size(tools) || system)
    {
        size_t system_start = buffer.length;
        if (!literal(&buffer, "<|turn>system\n", error) || (enable_thinking && !literal(&buffer, "<|think|>\n", error)))
            goto fail;
        if (system && !message_content(&buffer, json_obj_get(first, "content"), false, true, false, error))
            goto fail;
        if (!declarations(&buffer, tools, error) || !literal(&buffer, "<turn|>\n", error) || !retain(&buffer, system_start, error))
            goto fail;
        if (start_prefix_bytes && count == (system ? 2u : 1u) && last_user == count - 1)
            prefix_bytes = buffer.length;
    }
    bool previous_assistant = false;
    bool final_responses = false;
    bool final_calls = false;
    for (size_t i = system ? 1 : 0; i < count; ++i)
    {
        json_val *message = json_arr_get(messages, i);
        json_val *role = json_obj_get(message, "role");
        if (json_equals_str(role, "tool"))
        {
            rtx_error(error, "messages[%zu] is a tool result without a preceding assistant call", i);
            goto fail;
        }
        bool assistant = json_equals_str(role, "assistant");
        if ((!assistant || !previous_assistant) && !literal(&buffer, assistant ? "<|turn>model\n" : "<|turn>user\n", error))
            goto fail;
        json_val *native_parts = json_obj_get(message, "native_parts");
        if (native_parts && !previous_assistant && !enable_thinking && !literal(&buffer, empty_thought, error))
            goto fail;
        json_val *reasoning = json_obj_get(message, "reasoning");
        if (!reasoning || json_is_null(reasoning))
            reasoning = json_obj_get(message, "reasoning_content");
        bool include_reasoning = last_user == SIZE_MAX || i > last_user;
        if (native_parts && final_responses && enable_thinking && include_reasoning)
        {
            /* Generation after results receives an open thought even when it emits no reasoning text. */
            json_val *first_piece = json_arr_get(json_arr_get(native_parts, 0), 0);
            if (!json_is_obj(first_piece) && !truthy(reasoning) && !literal(&buffer, empty_thought, error))
                goto fail;
        }
        if (assistant && truthy(reasoning) && include_reasoning)
            if (!literal(&buffer, "<|channel>thought\n", error) || !tool_string(&buffer, reasoning, error) || !literal(&buffer, "\n<channel|>", error))
                goto fail;
        json_val *calls = json_obj_get(message, "tool_calls");
        size_t call_count = json_arr_size(calls);
        size_t tool_start = buffer.length;
        size_t next = i + 1;
        if (!tool_history(&buffer, messages, calls, native_parts, enable_thinking && include_reasoning, &next, error))
            goto fail;
        bool responses = next > i + 1;
        if (!native_parts && !retain(&buffer, tool_start, error))
            goto fail;
        json_val *content = json_obj_get(message, "content");
        size_t content_start = buffer.length;
        if (!message_content(&buffer, content, assistant, false, images && !assistant, error))
            goto fail;
        bool has_content = buffer.length > content_start;
        bool continues = assistant && json_equals_str(json_obj_get(json_arr_get(messages, next), "role"), "assistant") && (!call_count || responses);
        if (call_count && !responses)
        {
            size_t start = buffer.length;
            if (!literal(&buffer, "<|tool_response>", error) || !retain(&buffer, start, error))
                goto fail;
        }
        else if (!continues && !(responses && !has_content && next == count) && !literal(&buffer, "<turn|>\n", error))
            goto fail;
        if (last_user_bytes && i == last_user)
            *last_user_bytes = buffer.length;
        previous_assistant = assistant;
        final_responses = responses;
        final_calls = call_count && !responses;
        i = next - 1;
    }
    if (!final_responses && !final_calls)
    {
        if (!literal(&buffer, "<|turn>model\n", error) || (!enable_thinking && !literal(&buffer, empty_thought, error)))
            goto fail;
    }
    else if (final_responses && enable_thinking && !literal(&buffer, "<|channel>thought\n", error))
        goto fail;
    freelocale(buffer.locale);
    *prompt = buffer.data;
    *length = buffer.length;
    if (start_prefix_bytes)
        *start_prefix_bytes = prefix_bytes;
    if (spans)
    {
        *spans = buffer.spans;
        *span_count = buffer.span_count;
    }
    if (images)
    {
        *images = buffer.images;
        *image_count = buffer.image_count;
    }
    if (literal_spans)
    {
        *literal_spans = buffer.literal_spans;
        *literal_count = buffer.literal_count;
    }
    return true;
fail:
    if (error && !error->message[0])
        rtx_error(error, "Chat content must contain valid UTF-8");
    freelocale(buffer.locale);
    free(buffer.data);
    free(buffer.spans);
    free(buffer.images);
    free(buffer.literal_spans);
    return false;
}

bool rtx_chat_render_multimodal(json_val *messages, json_val *tools, bool enable_thinking,
    char **prompt, size_t *length, RtxByteSpan **spans, size_t *span_count, RtxChatImage **images, size_t *image_count, RtxError *error)
{
    return rtx_chat_render_multimodal_prefix(messages, tools, enable_thinking, prompt, length, spans, span_count, images, image_count, NULL, error);
}

bool rtx_chat_render_multimodal_prefix(json_val *messages, json_val *tools, bool enable_thinking,
    char **prompt, size_t *length, RtxByteSpan **spans, size_t *span_count, RtxChatImage **images, size_t *image_count,
    size_t *start_prefix_bytes, RtxError *error)
{
    return render_multimodal(messages, tools, enable_thinking, prompt, length, spans, span_count, images, image_count,
        NULL, NULL, start_prefix_bytes, NULL, error);
}

bool rtx_chat_render_native(json_val *messages, json_val *tools, bool enable_thinking, char **prompt, size_t *length,
    RtxByteSpan **spans, size_t *span_count, RtxChatImage **images, size_t *image_count, RtxByteSpan **literal_spans,
    size_t *literal_count, size_t *start_prefix_bytes, size_t *last_user_bytes, RtxError *error)
{
    return render_multimodal(messages, tools, enable_thinking, prompt, length, spans, span_count, images, image_count,
        literal_spans, literal_count, start_prefix_bytes, last_user_bytes, error);
}

bool rtx_chat_tokenize_native_prefix(const RtxTokenizer *tokenizer, const char *prompt, size_t length, const RtxByteSpan *spans, size_t span_count,
    const RtxByteSpan *literal_spans, size_t literal_count, const RtxChatImage *images, size_t image_count,
    const uint32_t *soft_token_counts, uint32_t *soft_token_starts, RtxTokens *tokens, RtxTokenPins *pins,
    size_t start_prefix_bytes, uint32_t *start_prefix_tokens, RtxError *error)
{
    if (!image_count)
        return rtx_tokenizer_encode_native_prefix(tokenizer, prompt, length, spans, span_count, literal_spans, literal_count,
            NULL, 0, tokens, pins, start_prefix_bytes, start_prefix_tokens, error);
    if (tokens)
        *tokens = (RtxTokens){0};
    if (pins)
        *pins = (RtxTokenPins){0};
    if (start_prefix_tokens)
        *start_prefix_tokens = 0;
    if (!images || !soft_token_counts || !soft_token_starts || image_count > SIZE_MAX / sizeof(RtxImageTokens))
    {
        rtx_error(error, "Chat requires a token count and start for each image");
        return false;
    }
    RtxImageTokens *groups = malloc(image_count * sizeof(RtxImageTokens));
    if (!groups)
    {
        rtx_error(error, "Cannot allocate chat image tokens");
        return false;
    }
    for (size_t i = 0; i < image_count; ++i)
        groups[i] = (RtxImageTokens){images[i].marker, soft_token_counts[i], 0};
    bool ok = rtx_tokenizer_encode_native_prefix(tokenizer, prompt, length, spans, span_count, literal_spans, literal_count,
        groups, image_count, tokens, pins, start_prefix_bytes, start_prefix_tokens, error);
    if (ok)
        for (size_t i = 0; i < image_count; ++i)
            soft_token_starts[i] = groups[i].start;
    free(groups);
    return ok;
}

bool rtx_chat_tokenize_images_prefix(const RtxTokenizer *tokenizer, const char *prompt, size_t length, const RtxByteSpan *spans, size_t span_count,
    const RtxChatImage *images, size_t image_count, const uint32_t *soft_token_counts, uint32_t *soft_token_starts,
    RtxTokens *tokens, RtxTokenPins *pins, size_t start_prefix_bytes, uint32_t *start_prefix_tokens, RtxError *error)
{
    return rtx_chat_tokenize_native_prefix(tokenizer, prompt, length, spans, span_count, NULL, 0, images, image_count,
        soft_token_counts, soft_token_starts, tokens, pins, start_prefix_bytes, start_prefix_tokens, error);
}
