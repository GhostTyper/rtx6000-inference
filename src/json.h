#ifndef RTX_JSON_H
#define RTX_JSON_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#define JSON_MAX_DEPTH 1024

typedef struct json_doc json_doc;
typedef struct json_val json_val;
typedef json_doc json_mut_doc;
typedef json_val json_mut_val;

typedef struct
{
    void *(*malloc)(void *ctx, size_t size);
    void *(*realloc)(void *ctx, void *ptr, size_t old_size, size_t size);
    void (*free)(void *ctx, void *ptr);
    void *ctx;
} json_alloc;

typedef enum
{
    JSON_INVALID,
    JSON_NULL,
    JSON_FALSE,
    JSON_TRUE,
    JSON_UINT,
    JSON_SINT,
    JSON_REAL,
    JSON_STR,
    JSON_RAW,
    JSON_ARR,
    JSON_OBJ
} json_kind;

struct json_val
{
    json_kind kind;
    bool array_indexed;
    size_t length;
    union
    {
        uint64_t unsigned_integer;
        int64_t signed_integer;
        double real;
        struct
        {
            const char *bytes;
            json_val *member;
        } text;
        json_val *inline_items[2];
        struct
        {
            json_val **items;
            size_t capacity;
        } indexed;
        struct
        {
            struct json_object *members;
            json_doc *doc;
        } object;
    } data;
};

typedef uint32_t json_read_flag;
typedef uint32_t json_write_flag;

enum
{
    JSON_READ_BIGNUM_AS_RAW = 1u << 7
};

enum
{
    JSON_WRITE_PRETTY = 1u << 0,
    JSON_WRITE_ESCAPE_UNICODE = 1u << 1,
    JSON_WRITE_NEWLINE_AT_END = 1u << 7
};

enum
{
    JSON_READ_SUCCESS = 0,
    JSON_READ_ERROR_INVALID_PARAMETER = 1,
    JSON_READ_ERROR_MEMORY_ALLOCATION = 2,
    JSON_READ_ERROR_EMPTY_CONTENT = 3,
    JSON_READ_ERROR_UNEXPECTED_CONTENT = 4,
    JSON_READ_ERROR_UNEXPECTED_END = 5,
    JSON_READ_ERROR_UNEXPECTED_CHARACTER = 6,
    JSON_READ_ERROR_JSON_STRUCTURE = 7,
    JSON_READ_ERROR_INVALID_NUMBER = 9,
    JSON_READ_ERROR_INVALID_STRING = 10,
    JSON_READ_ERROR_LITERAL = 11,
    JSON_READ_ERROR_FILE_OPEN = 12,
    JSON_READ_ERROR_FILE_READ = 13,
    JSON_READ_ERROR_DEPTH = 15,
    JSON_READ_ERROR_MEMORY_LIMIT = 16
};

enum
{
    JSON_WRITE_SUCCESS = 0,
    JSON_WRITE_ERROR_INVALID_PARAMETER,
    JSON_WRITE_ERROR_MEMORY_ALLOCATION,
    JSON_WRITE_ERROR_INVALID_VALUE_TYPE,
    JSON_WRITE_ERROR_NAN_OR_INF,
    JSON_WRITE_ERROR_FILE_OPEN,
    JSON_WRITE_ERROR_FILE_WRITE,
    JSON_WRITE_ERROR_INVALID_STRING,
    JSON_WRITE_ERROR_DEPTH
};

typedef struct
{
    uint32_t code;
    const char *msg;
    size_t pos;
} json_read_err;

typedef struct
{
    uint32_t code;
    const char *msg;
} json_write_err;

json_doc *json_read(const char *data, size_t length, json_read_flag flags);
json_doc *json_read_opts(const char *data, size_t length, json_read_flag flags, const json_alloc *allocator, json_read_err *error);
/* Parsing may modify length + 1 bytes. Keep the buffer alive while using the document or its strings. */
json_doc *json_read_inplace(char *data, size_t length, json_read_flag flags, json_read_err *error);
json_doc *json_read_inplace_bounded(char *data, size_t length, json_read_flag flags, size_t memory_limit, json_read_err *error);
json_doc *json_read_file(const char *path, json_read_flag flags, const json_alloc *allocator, json_read_err *error);
char *json_val_write(const json_val *value, json_write_flag flags, size_t *length);
char *json_mut_val_write(const json_mut_val *value, json_write_flag flags, size_t *length);
char *json_mut_write(const json_mut_doc *doc, json_write_flag flags, size_t *length);
bool json_mut_write_file(const char *path, const json_mut_doc *doc, json_write_flag flags, const json_alloc *allocator, json_write_err *error);

json_mut_doc *json_mut_doc_new(const json_alloc *allocator);
json_val *json_doc_get_root(const json_doc *doc);
void json_mut_doc_set_root(json_mut_doc *doc, json_mut_val *root);
void json_doc_free(json_doc *doc);

/* Reader helpers. Text retained by the document is length-delimited. */
void json_doc_set_memory_limit(json_doc *doc, size_t limit);
bool json_doc_memory_limit_hit(const json_doc *doc);
void *json_doc_alloc(json_doc *doc, size_t size);
char *json_doc_text_alloc(json_doc *doc, size_t size);
json_val *json_new_text(json_doc *doc, json_kind kind, const char *text, size_t length);

/* A valid partial prefix returns its full width without setting the code point. */
static inline size_t json_decode_utf8(const char *text, size_t length, uint32_t *code)
{
    if (!length)
        return 0;
    unsigned char first = (unsigned char)text[0];
    if (first < 0x80)
    {
        if (code)
            *code = first;
        return 1;
    }
    if (first < 0xc2 || first > 0xf4)
        return 0;
    size_t width = first < 0xe0 ? 2 : first < 0xf0 ? 3 : 4;
    uint32_t value = first & (0x7fu >> width);
    for (size_t i = 1; i < width && i < length; ++i)
    {
        unsigned char byte = (unsigned char)text[i];
        if (byte < 0x80 || byte > 0xbf)
            return 0;
        if (i == 1 && ((first == 0xe0 && byte < 0xa0) || (first == 0xed && byte > 0x9f) ||
                       (first == 0xf0 && byte < 0x90) || (first == 0xf4 && byte > 0x8f)))
            return 0;
        value = (value << 6) | (byte & 0x3f);
    }
    if (code && length >= width)
        *code = value;
    return width;
}

static inline bool json_is_arr(const json_val *value)
{
    return value && value->kind == JSON_ARR;
}

static inline bool json_is_obj(const json_val *value)
{
    return value && value->kind == JSON_OBJ;
}

static inline bool json_is_str(const json_val *value)
{
    return value && value->kind == JSON_STR;
}

static inline bool json_is_raw(const json_val *value)
{
    return value && value->kind == JSON_RAW;
}

static inline bool json_is_null(const json_val *value)
{
    return value && value->kind == JSON_NULL;
}

static inline bool json_is_false(const json_val *value)
{
    return value && value->kind == JSON_FALSE;
}

static inline bool json_is_true(const json_val *value)
{
    return value && value->kind == JSON_TRUE;
}

static inline bool json_is_bool(const json_val *value)
{
    return value && (value->kind == JSON_FALSE || value->kind == JSON_TRUE);
}

static inline bool json_is_uint(const json_val *value)
{
    return value && value->kind == JSON_UINT;
}

static inline bool json_is_sint(const json_val *value)
{
    return value && value->kind == JSON_SINT;
}

static inline bool json_is_real(const json_val *value)
{
    return value && value->kind == JSON_REAL;
}

static inline bool json_is_int(const json_val *value)
{
    return value && (value->kind == JSON_UINT || value->kind == JSON_SINT);
}

static inline bool json_is_num(const json_val *value)
{
    return value && (value->kind == JSON_UINT || value->kind == JSON_SINT || value->kind == JSON_REAL);
}

static inline bool json_get_bool(const json_val *value)
{
    return json_is_true(value);
}

static inline uint64_t json_get_uint(const json_val *value)
{
    return json_is_uint(value) ? value->data.unsigned_integer : json_is_sint(value) ? (uint64_t)value->data.signed_integer : 0;
}

static inline int64_t json_get_sint(const json_val *value)
{
    return json_is_sint(value) ? value->data.signed_integer : json_is_uint(value) ? (int64_t)value->data.unsigned_integer : 0;
}

static inline int json_get_int(const json_val *value)
{
    return (int)json_get_sint(value);
}

static inline double json_get_real(const json_val *value)
{
    return json_is_real(value) ? value->data.real : 0;
}

static inline double json_get_num(const json_val *value)
{
    return json_is_uint(value) ? (double)value->data.unsigned_integer :
           json_is_sint(value) ? (double)value->data.signed_integer : json_get_real(value);
}

static inline size_t json_get_len(const json_val *value)
{
    return value ? value->length : 0;
}

static inline const char *json_get_str(const json_val *value)
{
    return json_is_str(value) ? value->data.text.bytes : NULL;
}

static inline const char *json_get_raw(const json_val *value)
{
    return json_is_raw(value) ? value->data.text.bytes : NULL;
}

bool json_equals_str(const json_val *value, const char *text);
bool json_equals(const json_val *left, const json_val *right);

typedef struct
{
    json_val *const *items;
    size_t index;
    size_t length;
} json_arr_iter;

static inline size_t json_arr_size(const json_val *array)
{
    return json_is_arr(array) ? array->length : 0;
}

static inline json_val *const *json_arr_items(const json_val *array)
{
    return array->array_indexed ? array->data.indexed.items : array->data.inline_items;
}

static inline json_val *json_arr_get(const json_val *array, size_t index)
{
    return index < json_arr_size(array) ? json_arr_items(array)[index] : NULL;
}

static inline json_arr_iter json_arr_iter_with(const json_val *array)
{
    size_t length = json_arr_size(array);
    return (json_arr_iter){length ? json_arr_items(array) : NULL, 0, length};
}

static inline json_val *json_arr_iter_next(json_arr_iter *iterator)
{
    return iterator && iterator->index < iterator->length ? iterator->items[iterator->index++] : NULL;
}

#define json_arr_foreach(array, idx, count, item) \
    for (json_arr_iter json_iterator_ = json_arr_iter_with(array); \
         (idx) = json_iterator_.index, (count) = json_iterator_.length, (item) = json_arr_iter_next(&json_iterator_), (idx) < (count);)

typedef struct
{
    json_val *const *keys;
    size_t index;
    size_t length;
} json_obj_iter;

static inline size_t json_obj_size(const json_val *object)
{
    return json_is_obj(object) ? object->length : 0;
}

json_val *json_obj_get(const json_val *object, const char *key);
json_val *json_obj_getn(const json_val *object, const char *key, size_t length);
json_obj_iter json_obj_iter_with(const json_val *object);

static inline json_val *json_obj_iter_next(json_obj_iter *iterator)
{
    return iterator && iterator->index < iterator->length ? iterator->keys[iterator->index++] : NULL;
}

static inline json_val *json_obj_iter_get_val(const json_val *key)
{
    return json_is_str(key) ? key->data.text.member : NULL;
}

#define json_obj_foreach(object, idx, count, key, value) \
    for (json_obj_iter json_iterator_ = json_obj_iter_with(object); \
         (idx) = json_iterator_.index, (count) = json_iterator_.length, (key) = json_obj_iter_next(&json_iterator_), \
         (value) = json_obj_iter_get_val(key), (idx) < (count);)

json_mut_val *json_mut_null(json_mut_doc *doc);
json_mut_val *json_mut_bool(json_mut_doc *doc, bool value);
json_mut_val *json_mut_uint(json_mut_doc *doc, uint64_t value);
json_mut_val *json_mut_sint(json_mut_doc *doc, int64_t value);
json_mut_val *json_mut_real(json_mut_doc *doc, double value);
json_mut_val *json_mut_strncpy(json_mut_doc *doc, const char *text, size_t length);
json_mut_val *json_mut_rawcpy(json_mut_doc *doc, const char *text);
bool json_mut_set_real(json_mut_val *value, double number);

json_mut_val *json_mut_arr(json_mut_doc *doc);
json_mut_val *json_mut_arr_with_uint32(json_mut_doc *doc, const uint32_t *values, size_t count);
bool json_mut_arr_append(json_mut_val *array, json_mut_val *value);
bool json_mut_arr_add_uint(json_mut_doc *doc, json_mut_val *array, uint64_t value);
bool json_mut_arr_remove_range(json_mut_val *array, size_t first, size_t count);

json_mut_val *json_mut_obj(json_mut_doc *doc);
bool json_mut_obj_add(json_mut_val *object, json_mut_val *key, json_mut_val *value);
bool json_mut_obj_add_val(json_mut_doc *doc, json_mut_val *object, const char *key, json_mut_val *value);
bool json_mut_obj_add_null(json_mut_doc *doc, json_mut_val *object, const char *key);
bool json_mut_obj_add_bool(json_mut_doc *doc, json_mut_val *object, const char *key, bool value);
bool json_mut_obj_add_uint(json_mut_doc *doc, json_mut_val *object, const char *key, uint64_t value);
bool json_mut_obj_add_int(json_mut_doc *doc, json_mut_val *object, const char *key, int64_t value);
bool json_mut_obj_add_real(json_mut_doc *doc, json_mut_val *object, const char *key, double value);
bool json_mut_obj_add_str(json_mut_doc *doc, json_mut_val *object, const char *key, const char *text);
bool json_mut_obj_add_strn(json_mut_doc *doc, json_mut_val *object, const char *key, const char *text, size_t length);
bool json_mut_obj_add_strcpy(json_mut_doc *doc, json_mut_val *object, const char *key, const char *text);
bool json_mut_obj_add_strncpy(json_mut_doc *doc, json_mut_val *object, const char *key, const char *text, size_t length);

json_mut_val *json_val_mut_copy(json_mut_doc *doc, const json_val *value);

#define json_mut_doc_get_root json_doc_get_root
#define json_mut_doc_free json_doc_free
#define json_mut_equals_str json_equals_str
#define json_mut_get_len json_get_len
#define json_mut_get_str json_get_str
#define json_mut_arr_add_val json_mut_arr_append
#define json_mut_arr_foreach json_arr_foreach
#define json_mut_arr_get json_arr_get
#define json_mut_arr_size json_arr_size
#define json_mut_obj_get json_obj_get
#define json_mut_obj_getn json_obj_getn
#define json_mut_val_mut_copy json_val_mut_copy

#endif
