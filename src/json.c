#include "json.h"

#include <assert.h>
#include <stdlib.h>
#include <string.h>

typedef max_align_t json_max_align_t;

typedef struct json_block
{
    struct json_block *next;
    size_t used;
    size_t capacity;
    _Alignas(json_max_align_t) unsigned char data[];
} json_block;

struct json_doc
{
    json_alloc allocator;
    json_block *block;
    size_t block_capacity;
    size_t memory_remaining;
    bool memory_limited, memory_limit_hit;
    json_val *root;
};

typedef struct
{
    json_val value;
    json_doc *doc;
} json_array;

typedef struct json_object
{
    json_val **keys;
    size_t capacity;
    size_t *index;
    size_t index_capacity;
} json_object;

json_mut_doc *json_mut_doc_new(const json_alloc *allocator)
{
    if (allocator && (!allocator->malloc || !allocator->realloc || !allocator->free))
        return NULL;
    json_doc *doc = allocator ? allocator->malloc(allocator->ctx, sizeof(*doc)) : malloc(sizeof(*doc));
    if (doc)
        *doc = (json_doc){.allocator = allocator ? *allocator : (json_alloc){0}, .block_capacity = 4096};
    return doc;
}

json_val *json_doc_get_root(const json_doc *doc)
{
    return doc ? doc->root : NULL;
}

void json_mut_doc_set_root(json_mut_doc *doc, json_mut_val *root)
{
    if (doc)
        doc->root = root;
}

void json_doc_set_memory_limit(json_doc *doc, size_t limit)
{
    assert(doc && !doc->block);
    doc->memory_limited = true;
    doc->memory_remaining = limit > sizeof(*doc) ? limit - sizeof(*doc) : 0;
}

bool json_doc_memory_limit_hit(const json_doc *doc)
{
    return doc->memory_limit_hit;
}

void json_doc_free(json_doc *doc)
{
    if (!doc)
        return;
    json_alloc allocator = doc->allocator;
    json_block *block = doc->block;
    while (block)
    {
        json_block *next = block->next;
        if (allocator.free)
            allocator.free(allocator.ctx, block);
        else
            free(block);
        block = next;
    }
    if (allocator.free)
        allocator.free(allocator.ctx, doc);
    else
        free(doc);
}

static void *json_arena_alloc(json_doc *doc, size_t size, size_t alignment)
{
    if (!doc || !size)
        return NULL;
    json_block *block = doc->block;
    if (block)
    {
        size_t padding = (0 - block->used) & (alignment - 1);
        size_t remaining = block->capacity - block->used;
        if (padding <= remaining && size <= remaining - padding)
        {
            size_t offset = block->used + padding;
            block->used = offset + size;
            return block->data + offset;
        }
    }

    size_t capacity = doc->block_capacity > size ? doc->block_capacity : size;
    if (capacity > SIZE_MAX - sizeof(json_block))
        return NULL;
    json_alloc *allocator = &doc->allocator;
    size_t bytes = sizeof(json_block) + capacity;
    if (doc->memory_limited && bytes > doc->memory_remaining)
    {
        doc->memory_limit_hit = true;
        return NULL;
    }
    json_block *next = allocator->malloc ? allocator->malloc(allocator->ctx, bytes) : malloc(bytes);
    if (!next)
        return NULL;
    if (doc->memory_limited)
        doc->memory_remaining -= bytes;
    next->capacity = capacity;
    next->used = size;
    if (capacity > doc->block_capacity && block)
    {
        /* Keep the current block available after an oversized allocation. */
        next->next = block->next;
        block->next = next;
    }
    else
    {
        next->next = block;
        doc->block = next;
        if (capacity == doc->block_capacity && doc->block_capacity < 1024 * 1024)
            doc->block_capacity *= 2;
    }
    return next->data;
}

void *json_doc_alloc(json_doc *doc, size_t size)
{
    return json_arena_alloc(doc, size, _Alignof(json_max_align_t));
}

char *json_doc_text_alloc(json_doc *doc, size_t size)
{
    return json_arena_alloc(doc, size, 1);
}

static json_val *json_new_value(json_doc *doc, json_kind kind)
{
    json_val *value = json_arena_alloc(doc, sizeof(*value), _Alignof(json_val));
    if (value)
        *value = (json_val){.kind = kind};
    return value;
}

json_val *json_new_text(json_doc *doc, json_kind kind, const char *text, size_t length)
{
    assert(kind == JSON_STR || kind == JSON_RAW);
    if (!text)
        return NULL;
    json_val *value = json_new_value(doc, kind);
    if (value)
    {
        value->length = length;
        value->data.text.bytes = text;
    }
    return value;
}

static json_mut_val *json_copy_text(json_mut_doc *doc, json_kind kind, const char *text, size_t length)
{
    if (!text || length == SIZE_MAX)
        return NULL;
    char *copy = json_doc_text_alloc(doc, length + 1);
    if (!copy)
        return NULL;
    memcpy(copy, text, length);
    copy[length] = '\0';
    return json_new_text(doc, kind, copy, length);
}

json_mut_val *json_mut_null(json_mut_doc *doc)
{
    return json_new_value(doc, JSON_NULL);
}

json_mut_val *json_mut_bool(json_mut_doc *doc, bool value)
{
    return json_new_value(doc, value ? JSON_TRUE : JSON_FALSE);
}

json_mut_val *json_mut_uint(json_mut_doc *doc, uint64_t number)
{
    json_mut_val *value = json_new_value(doc, JSON_UINT);
    if (value)
        value->data.unsigned_integer = number;
    return value;
}

json_mut_val *json_mut_sint(json_mut_doc *doc, int64_t number)
{
    json_mut_val *value = json_new_value(doc, JSON_SINT);
    if (value)
        value->data.signed_integer = number;
    return value;
}

json_mut_val *json_mut_real(json_mut_doc *doc, double number)
{
    json_mut_val *value = json_new_value(doc, JSON_REAL);
    if (value)
        value->data.real = number;
    return value;
}

json_mut_val *json_mut_strncpy(json_mut_doc *doc, const char *text, size_t length)
{
    return json_copy_text(doc, JSON_STR, text, length);
}

json_mut_val *json_mut_rawcpy(json_mut_doc *doc, const char *text)
{
    return text ? json_copy_text(doc, JSON_RAW, text, strlen(text)) : NULL;
}

bool json_mut_set_real(json_mut_val *value, double number)
{
    if (!value)
        return false;
    *value = (json_val){.kind = JSON_REAL, .data.real = number};
    return true;
}

json_mut_val *json_mut_arr(json_mut_doc *doc)
{
    json_array *array = json_arena_alloc(doc, sizeof(*array), _Alignof(json_array));
    if (!array)
        return NULL;
    *array = (json_array){.value.kind = JSON_ARR, .doc = doc};
    return &array->value;
}

json_mut_val *json_mut_arr_with_uint32(json_mut_doc *doc, const uint32_t *values, size_t count)
{
    if ((count && !values) || count > SIZE_MAX / sizeof(json_val))
        return NULL;
    json_val *array = json_mut_arr(doc);
    if (!array || !count)
        return array;
    json_val *elements = json_arena_alloc(doc, count * sizeof(*elements), _Alignof(json_val));
    if (!elements)
        return NULL;
    json_val **items = array->data.inline_items;
    if (count > 2)
    {
        items = json_arena_alloc(doc, count * sizeof(*items), _Alignof(json_val *));
        if (!items)
            return NULL;
        array->array_indexed = true;
        array->data.indexed.items = items;
        array->data.indexed.capacity = count;
    }
    for (size_t i = 0; i < count; ++i)
    {
        elements[i] = (json_val){.kind = JSON_UINT, .data.unsigned_integer = values[i]};
        items[i] = &elements[i];
    }
    array->length = count;
    return array;
}

static json_val **json_grow_items(json_doc *doc, json_val *const *items, size_t length, size_t *capacity)
{
    if (length > SIZE_MAX / sizeof(json_val *) / 2)
        return NULL;
    size_t next_capacity = length < 4 ? 4 : length * 2;
    json_val **next = json_arena_alloc(doc, next_capacity * sizeof(*next), _Alignof(json_val *));
    if (!next)
        return NULL;
    if (length)
        memcpy(next, items, length * sizeof(*next));
    *capacity = next_capacity;
    return next;
}

bool json_mut_arr_append(json_mut_val *array, json_mut_val *value)
{
    if (!value || !json_is_arr(array) || array == value)
        return false;
    size_t length = array->length;
    if (!array->array_indexed && length < 2)
        array->data.inline_items[length] = value;
    else
    {
        if (!array->array_indexed || length == array->data.indexed.capacity)
        {
            size_t capacity;
            json_val **items = json_grow_items(((json_array *)array)->doc, json_arr_items(array), length, &capacity);
            if (!items)
                return false;
            array->data.indexed.items = items;
            array->data.indexed.capacity = capacity;
            array->array_indexed = true;
        }
        array->data.indexed.items[length] = value;
    }
    array->length = length + 1;
    return true;
}

bool json_mut_arr_add_uint(json_mut_doc *doc, json_mut_val *array, uint64_t value)
{
    return json_mut_arr_append(array, json_mut_uint(doc, value));
}

bool json_mut_arr_remove_range(json_mut_val *array, size_t first, size_t count)
{
    if (!json_is_arr(array) || count > array->length || first > array->length - count)
        return false;
    if (count)
    {
        json_val **items = array->array_indexed ? array->data.indexed.items : array->data.inline_items;
        array->length -= count;
        memmove(items + first, items + first + count, (array->length - first) * sizeof(*items));
    }
    return true;
}

json_mut_val *json_mut_obj(json_mut_doc *doc)
{
    json_mut_val *value = json_new_value(doc, JSON_OBJ);
    if (value)
        value->data.object.doc = doc;
    return value;
}

static bool json_text_matches(const json_val *value, const char *text, size_t length)
{
    return value->length == length && !memcmp(value->data.text.bytes, text, length);
}

bool json_equals_str(const json_val *value, const char *text)
{
    return json_is_str(value) && text && json_text_matches(value, text, strlen(text));
}

static uint64_t json_key_hash(const json_object *object, const char *text, size_t length)
{
    uint64_t hash = UINT64_C(14695981039346656037);
    for (size_t i = 0; i < length; ++i)
        hash = (hash ^ (unsigned char)text[i]) * UINT64_C(1099511628211);
    hash ^= (uintptr_t)object;
    hash = (hash ^ (hash >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    hash = (hash ^ (hash >> 27)) * UINT64_C(0x94d049bb133111eb);
    return hash ^ (hash >> 31);
}

static size_t json_index_slot(const json_object *object, const char *text, size_t length)
{
    size_t mask = object->index_capacity - 1;
    size_t slot = (size_t)json_key_hash(object, text, length) & mask;
    while (object->index[slot])
    {
        if (json_text_matches(object->keys[object->index[slot] - 1], text, length))
            break;
        slot = (slot + 1) & mask;
    }
    return slot;
}

static void json_index_key(json_object *object, const json_val *key, size_t position)
{
    size_t slot = json_index_slot(object, key->data.text.bytes, key->length);
    if (object->index[slot] == 0)
        object->index[slot] = position + 1;
}

static bool json_grow_index(json_doc *doc, json_object *object, size_t length, size_t capacity)
{
    if (capacity > SIZE_MAX / sizeof(*object->index))
        return false;
    size_t bytes = capacity * sizeof(*object->index);
    size_t *index = json_arena_alloc(doc, bytes, _Alignof(size_t));
    if (!index)
        return false;
    memset(index, 0, bytes);
    object->index = index;
    object->index_capacity = capacity;
    for (size_t i = 0; i < length; ++i)
        json_index_key(object, object->keys[i], i);
    return true;
}

bool json_mut_obj_add(json_mut_val *object, json_mut_val *key, json_mut_val *value)
{
    if (!json_is_obj(object) || !json_is_str(key) || key->data.text.member || !value || key == value || object == value)
        return false;
    json_doc *doc = object->data.object.doc;
    json_object *members = object->data.object.members;
    if (!members)
    {
        members = json_arena_alloc(doc, sizeof(*members), _Alignof(json_object));
        if (!members)
            return false;
        *members = (json_object){0};
        object->data.object.members = members;
    }
    size_t length = object->length;
    if (length == members->capacity)
    {
        json_val **keys = json_grow_items(doc, members->keys, length, &members->capacity);
        if (!keys)
            return false;
        members->keys = keys;
    }
    if (length >= 16 && length >= members->index_capacity / 2)
    {
        size_t capacity = members->index_capacity ? members->index_capacity * 2 : 64;
        if (capacity < members->index_capacity || !json_grow_index(doc, members, length, capacity))
            return false;
    }
    members->keys[length] = key;
    key->data.text.member = value;
    if (members->index)
        json_index_key(members, key, length);
    object->length = length + 1;
    return true;
}

static json_val *json_obj_key(const json_val *object, const char *key, size_t length)
{
    if (!key || !json_obj_size(object))
        return NULL;
    const json_object *members = object->data.object.members;
    if (members->index)
    {
        size_t position = members->index[json_index_slot(members, key, length)];
        return position ? members->keys[position - 1] : NULL;
    }
    for (size_t i = 0; i < object->length; ++i)
        if (json_text_matches(members->keys[i], key, length))
            return members->keys[i];
    return NULL;
}

json_val *json_obj_getn(const json_val *object, const char *key, size_t length)
{
    return json_obj_iter_get_val(json_obj_key(object, key, length));
}

json_val *json_obj_get(const json_val *object, const char *key)
{
    return key ? json_obj_getn(object, key, strlen(key)) : NULL;
}

json_obj_iter json_obj_iter_with(const json_val *object)
{
    size_t length = json_obj_size(object);
    return (json_obj_iter){length ? object->data.object.members->keys : NULL, 0, length};
}

bool json_mut_obj_add_val(json_mut_doc *doc, json_mut_val *object, const char *key, json_mut_val *value)
{
    return value && key && json_mut_obj_add(object, json_new_text(doc, JSON_STR, key, strlen(key)), value);
}

bool json_mut_obj_add_null(json_mut_doc *doc, json_mut_val *object, const char *key)
{
    return json_mut_obj_add_val(doc, object, key, json_mut_null(doc));
}

bool json_mut_obj_add_bool(json_mut_doc *doc, json_mut_val *object, const char *key, bool value)
{
    return json_mut_obj_add_val(doc, object, key, json_mut_bool(doc, value));
}

bool json_mut_obj_add_uint(json_mut_doc *doc, json_mut_val *object, const char *key, uint64_t value)
{
    return json_mut_obj_add_val(doc, object, key, json_mut_uint(doc, value));
}

bool json_mut_obj_add_int(json_mut_doc *doc, json_mut_val *object, const char *key, int64_t value)
{
    return json_mut_obj_add_val(doc, object, key, json_mut_sint(doc, value));
}

bool json_mut_obj_add_real(json_mut_doc *doc, json_mut_val *object, const char *key, double value)
{
    return json_mut_obj_add_val(doc, object, key, json_mut_real(doc, value));
}

bool json_mut_obj_add_str(json_mut_doc *doc, json_mut_val *object, const char *key, const char *text)
{
    return text && json_mut_obj_add_strn(doc, object, key, text, strlen(text));
}

bool json_mut_obj_add_strn(json_mut_doc *doc, json_mut_val *object, const char *key, const char *text, size_t length)
{
    return json_mut_obj_add_val(doc, object, key, json_new_text(doc, JSON_STR, text, length));
}

bool json_mut_obj_add_strcpy(json_mut_doc *doc, json_mut_val *object, const char *key, const char *text)
{
    return text && json_mut_obj_add_strncpy(doc, object, key, text, strlen(text));
}

bool json_mut_obj_add_strncpy(json_mut_doc *doc, json_mut_val *object, const char *key, const char *text, size_t length)
{
    return json_mut_obj_add_val(doc, object, key, json_mut_strncpy(doc, text, length));
}

static json_mut_val *json_copy_value(json_mut_doc *doc, const json_val *value, size_t depth)
{
    if (!value)
        return NULL;
    json_mut_val *copy;
    switch (value->kind)
    {
        case JSON_STR:
        case JSON_RAW:
            return json_copy_text(doc, value->kind, value->data.text.bytes, value->length);
        case JSON_ARR:
            if (depth >= JSON_MAX_DEPTH)
                return NULL;
            copy = json_mut_arr(doc);
            if (!copy)
                return NULL;
            for (size_t i = 0; i < value->length; ++i)
                if (!json_mut_arr_append(copy, json_copy_value(doc, json_arr_items(value)[i], depth + 1)))
                    return NULL;
            return copy;
        case JSON_OBJ:
            if (depth >= JSON_MAX_DEPTH)
                return NULL;
            copy = json_mut_obj(doc);
            if (!copy)
                return NULL;
            json_obj_iter iterator = json_obj_iter_with(value);
            json_val *key;
            while ((key = json_obj_iter_next(&iterator)))
            {
                json_val *new_key = json_copy_text(doc, JSON_STR, key->data.text.bytes, key->length);
                if (!new_key || !json_mut_obj_add(copy, new_key, json_copy_value(doc, key->data.text.member, depth + 1)))
                    return NULL;
            }
            return copy;
        case JSON_INVALID:
            return NULL;
        default:
            copy = json_new_value(doc, value->kind);
            if (copy)
                copy->data = value->data;
            return copy;
    }
}

json_mut_val *json_val_mut_copy(json_mut_doc *doc, const json_val *value)
{
    return doc ? json_copy_value(doc, value, 0) : NULL;
}

/* Compare duplicate members by their order within the same key. */
static const json_val *json_equal_key(const json_object *left, const json_object *right, const json_val *key,
                                      size_t position, size_t count)
{
    size_t occurrence = 0;
    for (size_t i = 0; i < position; ++i)
        occurrence += json_text_matches(left->keys[i], key->data.text.bytes, key->length);
    for (size_t i = 0; i < count; ++i)
        if (json_text_matches(right->keys[i], key->data.text.bytes, key->length) && occurrence-- == 0)
            return right->keys[i];
    return NULL;
}

static bool json_equal_value(const json_val *left, const json_val *right, size_t depth)
{
    if (!left || !right)
        return false;
    if (left == right)
        return true;
    if (left->kind != right->kind)
    {
        if (json_is_sint(left) && json_is_uint(right))
            return left->data.signed_integer >= 0 && (uint64_t)left->data.signed_integer == right->data.unsigned_integer;
        if (json_is_uint(left) && json_is_sint(right))
            return right->data.signed_integer >= 0 && (uint64_t)right->data.signed_integer == left->data.unsigned_integer;
        return false;
    }
    if (left->length != right->length)
        return false;
    switch (left->kind)
    {
        case JSON_INVALID:
            return false;
        case JSON_NULL:
        case JSON_FALSE:
        case JSON_TRUE:
            return true;
        case JSON_UINT:
            return left->data.unsigned_integer == right->data.unsigned_integer;
        case JSON_SINT:
            return left->data.signed_integer == right->data.signed_integer;
        case JSON_REAL:
            return left->data.real == right->data.real;
        case JSON_STR:
        case JSON_RAW:
            return !memcmp(left->data.text.bytes, right->data.text.bytes, left->length);
        case JSON_ARR:
            if (depth >= JSON_MAX_DEPTH)
                return false;
            for (size_t i = 0; i < left->length; ++i)
                if (!json_equal_value(json_arr_items(left)[i], json_arr_items(right)[i], depth + 1))
                    return false;
            return true;
        case JSON_OBJ:
            if (depth >= JSON_MAX_DEPTH)
                return false;
            for (size_t i = 0; i < left->length; ++i)
            {
                const json_val *key = left->data.object.members->keys[i];
                const json_val *other = json_obj_key(right, key->data.text.bytes, key->length);
                if (other && json_obj_key(left, key->data.text.bytes, key->length) != key)
                    other = json_equal_key(left->data.object.members, right->data.object.members, key, i, right->length);
                if (!other || !json_equal_value(key->data.text.member, other->data.text.member, depth + 1))
                    return false;
            }
            return true;
    }
    return false;
}

bool json_equals(const json_val *left, const json_val *right)
{
    return json_equal_value(left, right, 0);
}
