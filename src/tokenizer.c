#include "tokenizer.h"

#include "json.h"
#include "image.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct
{
    const char *raw;
    size_t raw_length;
    const char *piece;
    size_t piece_length;
    unsigned char byte;
    bool fallback;
    bool special;
} Token;

typedef struct
{
    uint64_t pair;
    uint32_t rank;
    uint32_t result;
} Merge;

struct RtxTokenizer
{
    json_doc *document;
    Token *vocabulary;
    size_t vocabulary_count;
    uint32_t *word_hash;
    size_t word_capacity;
    Merge *merge_hash;
    size_t merge_capacity;
    uint32_t *added;
    size_t added_count;
    bool added_initial[256];
    uint32_t byte_ids[256];
    uint32_t space_id;
    char *pieces;
};

typedef struct
{
    size_t previous;
    size_t next;
    uint32_t id;
    bool alive;
} Symbol;

typedef struct
{
    uint32_t rank;
    uint32_t result;
    uint32_t left_id;
    uint32_t right_id;
    size_t left;
    size_t right;
} Candidate;

typedef struct
{
    Candidate *items;
    size_t count;
    size_t capacity;
} Heap;

typedef struct
{
    uint32_t *ids;
    size_t count;
    size_t capacity;
} TokenBuffer;

typedef struct
{
    const RtxByteSpan *spans;
    size_t count;
    size_t next;
    TokenBuffer output;
} PinBuffer;

static uint64_t hash_bytes(uint64_t hash, const char *bytes, size_t length)
{
    for (size_t i = 0; i < length; ++i)
    {
        hash ^= (unsigned char)bytes[i];
        hash *= UINT64_C(1099511628211);
    }
    return hash;
}

static uint64_t hash_pair(uint64_t value)
{
    value ^= value >> 30;
    value *= UINT64_C(0xbf58476d1ce4e5b9);
    value ^= value >> 27;
    value *= UINT64_C(0x94d049bb133111eb);
    return value ^ (value >> 31);
}

static bool word(const RtxTokenizer *tokenizer, const char *first, size_t first_length,
    const char *second, size_t second_length, uint32_t *id)
{
    if (first_length > SIZE_MAX - second_length)
        return false;
    uint64_t hash = hash_bytes(UINT64_C(14695981039346656037), first, first_length);
    hash = hash_bytes(hash, second, second_length);
    size_t slot = (size_t)hash & (tokenizer->word_capacity - 1);
    while (tokenizer->word_hash[slot])
    {
        uint32_t candidate = tokenizer->word_hash[slot] - 1;
        const Token *token = tokenizer->vocabulary + candidate;
        if (token->raw_length == first_length + second_length &&
            !memcmp(token->raw, first, first_length) &&
            (!second_length || !memcmp(token->raw + first_length, second, second_length)))
        {
            *id = candidate;
            return true;
        }
        slot = (slot + 1) & (tokenizer->word_capacity - 1);
    }
    return false;
}

static const Merge *merge(const RtxTokenizer *tokenizer, uint32_t left, uint32_t right)
{
    uint64_t pair = ((uint64_t)left << 32) | right;
    size_t slot = (size_t)hash_pair(pair) & (tokenizer->merge_capacity - 1);
    while (tokenizer->merge_hash[slot].rank)
    {
        if (tokenizer->merge_hash[slot].pair == pair)
            return tokenizer->merge_hash + slot;
        slot = (slot + 1) & (tokenizer->merge_capacity - 1);
    }
    return NULL;
}

static size_t utf8_width(const unsigned char *text, size_t length)
{
    if (!length)
        return 0;
    unsigned char first = text[0];
    if (first < 0x80)
        return 1;

    size_t width;
    uint32_t code;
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
    return width;
}

static bool valid_utf8(const char *text, size_t length)
{
    for (size_t position = 0; position < length;)
    {
        size_t width = utf8_width((const unsigned char *)text + position, length - position);
        if (!width)
            return false;
        position += width;
    }
    return true;
}

static bool equal(json_val *object, const char *key, const char *expected)
{
    return json_equals_str(json_obj_get(object, key), expected);
}

static bool null_field(json_val *object, const char *key)
{
    return json_is_null(json_obj_get(object, key));
}

static bool identity_sequence(json_val *value, const char *id, uint64_t type)
{
    json_val *sequence = json_obj_get(value, "Sequence");
    json_val *type_value = json_obj_get(sequence, "type_id");
    return json_is_obj(value) && json_obj_size(value) == 1 && json_is_obj(sequence) &&
        json_obj_size(sequence) == 2 && equal(sequence, "id", id) &&
        json_is_uint(type_value) && json_get_uint(type_value) == type;
}

static bool configuration(json_val *root)
{
    json_val *model = json_obj_get(root, "model");
    json_val *normalizer = json_obj_get(root, "normalizer");
    json_val *pre = json_obj_get(root, "pre_tokenizer");
    json_val *post = json_obj_get(root, "post_processor");
    json_val *single = json_obj_get(post, "single");
    json_val *pair = json_obj_get(post, "pair");
    json_val *decoder = json_obj_get(root, "decoder");
    json_val *decoders = json_obj_get(decoder, "decoders");
    json_val *replacement = json_arr_get(decoders, 0);
    return equal(root, "version", "1.0") && null_field(root, "padding") && null_field(root, "truncation") &&
        equal(model, "type", "BPE") && null_field(model, "dropout") && equal(model, "unk_token", "<unk>") &&
        null_field(model, "continuing_subword_prefix") && null_field(model, "end_of_word_suffix") &&
        json_is_true(json_obj_get(model, "byte_fallback")) && json_is_true(json_obj_get(model, "fuse_unk")) &&
        json_is_false(json_obj_get(model, "ignore_merges")) &&
        equal(normalizer, "type", "Replace") && equal(json_obj_get(normalizer, "pattern"), "String", " ") &&
        equal(normalizer, "content", "\xe2\x96\x81") && equal(pre, "type", "Split") &&
        equal(json_obj_get(pre, "pattern"), "String", " ") && equal(pre, "behavior", "MergedWithPrevious") &&
        json_is_false(json_obj_get(pre, "invert")) && equal(post, "type", "TemplateProcessing") &&
        json_is_arr(single) && json_arr_size(single) == 1 && identity_sequence(json_arr_get(single, 0), "A", 0) &&
        json_is_arr(pair) && json_arr_size(pair) == 2 && identity_sequence(json_arr_get(pair, 0), "A", 0) &&
        identity_sequence(json_arr_get(pair, 1), "B", 1) &&
        json_is_obj(json_obj_get(post, "special_tokens")) && !json_obj_size(json_obj_get(post, "special_tokens")) &&
        equal(decoder, "type", "Sequence") && json_is_arr(decoders) && json_arr_size(decoders) == 3 &&
        equal(replacement, "type", "Replace") && equal(json_obj_get(replacement, "pattern"), "String", "\xe2\x96\x81") &&
        equal(replacement, "content", " ") && equal(json_arr_get(decoders, 1), "type", "ByteFallback") &&
        equal(json_arr_get(decoders, 2), "type", "Fuse");
}

static int hexadecimal(unsigned char value)
{
    if (value >= '0' && value <= '9')
        return value - '0';
    if (value >= 'A' && value <= 'F')
        return value - 'A' + 10;
    return -1;
}

RtxTokenizer *rtx_tokenizer_open(const char *directory, RtxError *error)
{
    if (!directory || strlen(directory) > SIZE_MAX - 16)
    {
        rtx_error(error, "Tokenizer directory is invalid");
        return NULL;
    }

    size_t path_length = strlen(directory) + 16;
    char *path = malloc(path_length);
    if (!path)
    {
        rtx_error(error, "Cannot allocate tokenizer path");
        return NULL;
    }
    snprintf(path, path_length, "%s/tokenizer.json", directory);
    size_t file_length;
    char *file = rtx_read_file(path, &file_length, error);
    free(path);
    if (!file)
        return NULL;

    json_read_err json_error;
    json_doc *document = json_read_opts(file, file_length, 0, NULL, &json_error);
    free(file);
    if (!document)
    {
        rtx_error(error, "Invalid tokenizer.json at byte %zu: %s", json_error.pos, json_error.msg);
        return NULL;
    }

    RtxTokenizer *tokenizer = calloc(1, sizeof(RtxTokenizer));
    if (!tokenizer)
    {
        json_doc_free(document);
        rtx_error(error, "Cannot allocate tokenizer");
        return NULL;
    }
    tokenizer->document = document;
    json_val *root = json_doc_get_root(document);
    json_val *model = json_obj_get(root, "model");
    json_val *vocabulary = json_obj_get(model, "vocab");
    json_val *merges = json_obj_get(model, "merges");
    json_val *added = json_obj_get(root, "added_tokens");
    if (!configuration(root) || !json_is_obj(vocabulary) || json_obj_size(vocabulary) != 262144 ||
        !json_is_arr(merges) || json_arr_size(merges) != 514906 || !json_is_arr(added) || json_arr_size(added) != 24)
    {
        rtx_error(error, "Unsupported tokenizer.json; expected the Gemma 4 262144-token byte-fallback BPE configuration");
        goto fail;
    }

    tokenizer->vocabulary_count = 262144;
    tokenizer->word_capacity = 1048576;
    tokenizer->merge_capacity = 1048576;
    tokenizer->added_count = 24;
    tokenizer->vocabulary = calloc(tokenizer->vocabulary_count, sizeof(Token));
    tokenizer->word_hash = calloc(tokenizer->word_capacity, sizeof(uint32_t));
    tokenizer->merge_hash = calloc(tokenizer->merge_capacity, sizeof(Merge));
    tokenizer->added = calloc(tokenizer->added_count, sizeof(uint32_t));
    if (!tokenizer->vocabulary || !tokenizer->word_hash || !tokenizer->merge_hash || !tokenizer->added)
        goto allocation_failure;
    for (size_t i = 0; i < 256; ++i)
        tokenizer->byte_ids[i] = UINT32_MAX;

    size_t piece_bytes = 0;
    json_obj_iter iterator = json_obj_iter_with(vocabulary);
    json_val *key;
    while ((key = json_obj_iter_next(&iterator)))
    {
        json_val *value = json_obj_iter_get_val(key);
        if (!json_is_uint(value) || json_get_uint(value) >= tokenizer->vocabulary_count)
            goto invalid_vocabulary;
        uint32_t id = (uint32_t)json_get_uint(value);
        Token *token = tokenizer->vocabulary + id;
        if (token->raw)
            goto invalid_vocabulary;
        token->raw = json_get_str(key);
        token->raw_length = json_get_len(key);
        if (!token->raw_length || token->raw_length == SIZE_MAX || piece_bytes > SIZE_MAX - token->raw_length - 1)
            goto invalid_vocabulary;
        piece_bytes += token->raw_length + 1;
        size_t slot = (size_t)hash_bytes(UINT64_C(14695981039346656037), token->raw, token->raw_length) & (tokenizer->word_capacity - 1);
        while (tokenizer->word_hash[slot])
        {
            const Token *existing = tokenizer->vocabulary + tokenizer->word_hash[slot] - 1;
            if (existing->raw_length == token->raw_length && !memcmp(existing->raw, token->raw, token->raw_length))
                goto invalid_vocabulary;
            slot = (slot + 1) & (tokenizer->word_capacity - 1);
        }
        tokenizer->word_hash[slot] = id + 1;
    }
    tokenizer->pieces = malloc(piece_bytes);
    if (!tokenizer->pieces)
        goto allocation_failure;
    size_t piece_position = 0;
    for (size_t i = 0; i < tokenizer->vocabulary_count; ++i)
    {
        Token *token = tokenizer->vocabulary + i;
        if (!token->raw)
            goto invalid_vocabulary;
        if (token->raw_length == 6 && !memcmp(token->raw, "<0x", 3) && token->raw[5] == '>')
        {
            int high = hexadecimal((unsigned char)token->raw[3]);
            int low = hexadecimal((unsigned char)token->raw[4]);
            if (high >= 0 && low >= 0)
            {
                token->fallback = true;
                token->byte = (unsigned char)(high * 16 + low);
                tokenizer->byte_ids[token->byte] = (uint32_t)i;
                token->piece = (const char *)&token->byte;
                token->piece_length = 1;
                continue;
            }
        }
        token->piece = tokenizer->pieces + piece_position;
        for (size_t j = 0; j < token->raw_length;)
        {
            if (token->raw_length - j >= 3 && !memcmp(token->raw + j, "\xe2\x96\x81", 3))
            {
                tokenizer->pieces[piece_position++] = ' ';
                j += 3;
            }
            else
                tokenizer->pieces[piece_position++] = token->raw[j++];
        }
        token->piece_length = (size_t)(tokenizer->pieces + piece_position - token->piece);
        tokenizer->pieces[piece_position++] = '\0';
    }
    for (size_t i = 0; i < 256; ++i)
        if (tokenizer->byte_ids[i] == UINT32_MAX)
            goto invalid_vocabulary;
    if (!word(tokenizer, "\xe2\x96\x81", 3, NULL, 0, &tokenizer->space_id))
        goto invalid_vocabulary;

    for (size_t i = 0; i < tokenizer->added_count; ++i)
    {
        json_val *entry = json_arr_get(added, i);
        json_val *id_value = json_obj_get(entry, "id");
        json_val *content = json_obj_get(entry, "content");
        if (!json_is_uint(id_value) || json_get_uint(id_value) >= tokenizer->vocabulary_count ||
            !json_is_str(content) || !json_get_len(content) ||
            !json_is_false(json_obj_get(entry, "single_word")) || !json_is_false(json_obj_get(entry, "lstrip")) ||
            !json_is_false(json_obj_get(entry, "rstrip")) || !json_is_false(json_obj_get(entry, "normalized")) ||
            !json_is_true(json_obj_get(entry, "special")))
        {
            rtx_error(error, "Unsupported Gemma 4 added-token metadata");
            goto fail;
        }
        uint32_t id = (uint32_t)json_get_uint(id_value);
        Token *token = tokenizer->vocabulary + id;
        if (token->special || token->raw_length != json_get_len(content) ||
            memcmp(token->raw, json_get_str(content), token->raw_length))
            goto invalid_vocabulary;
        tokenizer->added[i] = id;
        tokenizer->added_initial[(unsigned char)token->raw[0]] = true;
        token->special = true;
    }

    json_arr_iter merge_iterator = json_arr_iter_with(merges);
    for (size_t i = 0; i < json_arr_size(merges); ++i)
    {
        json_val *entry = json_arr_iter_next(&merge_iterator);
        json_val *left = json_arr_get(entry, 0);
        json_val *right = json_arr_get(entry, 1);
        uint32_t left_id;
        uint32_t right_id;
        uint32_t result;
        if (!json_is_arr(entry) || json_arr_size(entry) != 2 || !json_is_str(left) || !json_is_str(right) ||
            !word(tokenizer, json_get_str(left), json_get_len(left), NULL, 0, &left_id) ||
            !word(tokenizer, json_get_str(right), json_get_len(right), NULL, 0, &right_id) ||
            !word(tokenizer, json_get_str(left), json_get_len(left), json_get_str(right), json_get_len(right), &result))
        {
            rtx_error(error, "Invalid BPE merge at rank %zu", i);
            goto fail;
        }
        uint64_t pair_value = ((uint64_t)left_id << 32) | right_id;
        size_t slot = (size_t)hash_pair(pair_value) & (tokenizer->merge_capacity - 1);
        while (tokenizer->merge_hash[slot].rank && tokenizer->merge_hash[slot].pair != pair_value)
            slot = (slot + 1) & (tokenizer->merge_capacity - 1);
        if (tokenizer->merge_hash[slot].rank)
        {
            rtx_error(error, "Duplicate BPE merge at rank %zu", i);
            goto fail;
        }
        tokenizer->merge_hash[slot].pair = pair_value;
        tokenizer->merge_hash[slot].rank = (uint32_t)i + 1;
        tokenizer->merge_hash[slot].result = result;
    }
    return tokenizer;

invalid_vocabulary:
    rtx_error(error, "Invalid or inconsistent Gemma 4 tokenizer vocabulary");
    goto fail;
allocation_failure:
    rtx_error(error, "Cannot allocate Gemma 4 tokenizer tables");
fail:
    rtx_tokenizer_close(tokenizer);
    return NULL;
}

void rtx_tokenizer_close(RtxTokenizer *tokenizer)
{
    if (!tokenizer)
        return;
    json_doc_free(tokenizer->document);
    free(tokenizer->vocabulary);
    free(tokenizer->word_hash);
    free(tokenizer->merge_hash);
    free(tokenizer->added);
    free(tokenizer->pieces);
    free(tokenizer);
}

static bool token_append(TokenBuffer *buffer, uint32_t id, RtxError *error)
{
    if (buffer->count == buffer->capacity)
    {
        size_t capacity = buffer->capacity ? buffer->capacity * 2 : 64;
        size_t bytes;
        if (capacity < buffer->capacity || !rtx_size_mul(capacity, sizeof(uint32_t), &bytes))
        {
            rtx_error(error, "Token sequence is too large");
            return false;
        }
        uint32_t *ids = realloc(buffer->ids, bytes);
        if (!ids)
        {
            rtx_error(error, "Cannot allocate token sequence");
            return false;
        }
        buffer->ids = ids;
        buffer->capacity = capacity;
    }
    buffer->ids[buffer->count++] = id;
    return true;
}

static bool pin_token(PinBuffer *pins, size_t start, size_t end, size_t index, RtxError *error)
{
    if (!pins)
        return true;
    while (pins->next < pins->count && pins->spans[pins->next].end <= start)
        ++pins->next;
    if (pins->next == pins->count || pins->spans[pins->next].start >= end)
        return true;
    if (index > UINT32_MAX)
    {
        rtx_error(error, "Pinned token index is too large");
        return false;
    }
    return token_append(&pins->output, (uint32_t)index, error);
}

static bool precedes(const Candidate *first, const Candidate *second)
{
    return first->rank < second->rank || (first->rank == second->rank && first->left < second->left);
}

static bool heap_push(Heap *heap, Candidate candidate, RtxError *error)
{
    if (heap->count == heap->capacity)
    {
        size_t capacity = heap->capacity ? heap->capacity * 2 : 64;
        size_t bytes;
        if (capacity < heap->capacity || !rtx_size_mul(capacity, sizeof(Candidate), &bytes))
        {
            rtx_error(error, "BPE input is too large");
            return false;
        }
        Candidate *items = realloc(heap->items, bytes);
        if (!items)
        {
            rtx_error(error, "Cannot allocate BPE merge heap");
            return false;
        }
        heap->items = items;
        heap->capacity = capacity;
    }
    size_t position = heap->count++;
    while (position)
    {
        size_t parent = (position - 1) / 2;
        if (!precedes(&candidate, heap->items + parent))
            break;
        heap->items[position] = heap->items[parent];
        position = parent;
    }
    heap->items[position] = candidate;
    return true;
}

static Candidate heap_pop(Heap *heap)
{
    Candidate result = heap->items[0];
    Candidate last = heap->items[--heap->count];
    if (!heap->count)
        return result;
    size_t position = 0;
    while (position < heap->count / 2)
    {
        size_t child = position * 2 + 1;
        if (child + 1 < heap->count && precedes(heap->items + child + 1, heap->items + child))
            ++child;
        if (!precedes(heap->items + child, &last))
            break;
        heap->items[position] = heap->items[child];
        position = child;
    }
    heap->items[position] = last;
    return result;
}

static bool propose(const RtxTokenizer *tokenizer, Symbol *symbols, size_t left, Heap *heap, RtxError *error)
{
    if (left == SIZE_MAX || symbols[left].next == SIZE_MAX)
        return true;
    size_t right = symbols[left].next;
    const Merge *rule = merge(tokenizer, symbols[left].id, symbols[right].id);
    if (!rule)
        return true;
    Candidate candidate = {rule->rank, rule->result, symbols[left].id, symbols[right].id, left, right};
    return heap_push(heap, candidate, error);
}

static bool encode_span(const RtxTokenizer *tokenizer, const char *text, size_t length, size_t text_offset,
    TokenBuffer *output, PinBuffer *pins, RtxError *error)
{
    if (!length)
        return true;
    if (pins)
    {
        while (pins->next < pins->count && pins->spans[pins->next].end <= text_offset)
            ++pins->next;
        if (pins->next == pins->count || pins->spans[pins->next].start >= text_offset + length)
            pins = NULL;
    }
    size_t symbol_bytes;
    if (!rtx_size_mul(length, sizeof(Symbol), &symbol_bytes))
    {
        rtx_error(error, "Tokenizer input is too large");
        return false;
    }
    size_t offset_bytes = 0;
    if (pins && !rtx_size_mul(length, sizeof(size_t), &offset_bytes))
    {
        rtx_error(error, "Tokenizer provenance is too large");
        return false;
    }
    Symbol *symbols = malloc(symbol_bytes);
    /* Preserve source offsets through merges, including byte fallback and the three-byte literal U+2581. */
    size_t *offsets = pins ? malloc(offset_bytes) : NULL;
    Heap heap = {0};
    if (!symbols || (pins && !offsets))
    {
        rtx_error(error, "Cannot allocate BPE input");
        free(symbols);
        free(offsets);
        return false;
    }

    size_t count = 0;
    for (size_t position = 0; position < length;)
    {
        size_t width = utf8_width((const unsigned char *)text + position, length - position);
        uint32_t id;
        if (offsets)
            offsets[count] = position;
        if (text[position] == ' ')
        {
            symbols[count].id = tokenizer->space_id;
            ++count;
        }
        else if (word(tokenizer, text + position, width, NULL, 0, &id))
        {
            symbols[count].id = id;
            ++count;
        }
        else
            for (size_t i = 0; i < width; ++i)
            {
                if (offsets)
                    offsets[count] = position + i;
                symbols[count++].id = tokenizer->byte_ids[(unsigned char)text[position + i]];
            }
        position += width;
    }
    for (size_t i = 0; i < count; ++i)
    {
        symbols[i].previous = i ? i - 1 : SIZE_MAX;
        symbols[i].next = i + 1 < count ? i + 1 : SIZE_MAX;
        symbols[i].alive = true;
    }
    for (size_t i = 0; i + 1 < count; ++i)
        if (!propose(tokenizer, symbols, i, &heap, error))
            goto fail;
    while (heap.count)
    {
        Candidate candidate = heap_pop(&heap);
        Symbol *left = symbols + candidate.left;
        Symbol *right = symbols + candidate.right;
        if (!left->alive || !right->alive || left->next != candidate.right ||
            left->id != candidate.left_id || right->id != candidate.right_id)
            continue;
        left->id = candidate.result;
        left->next = right->next;
        right->alive = false;
        if (right->next != SIZE_MAX)
            symbols[right->next].previous = candidate.left;
        if (!propose(tokenizer, symbols, left->previous, &heap, error) ||
            !propose(tokenizer, symbols, candidate.left, &heap, error))
            goto fail;
    }
    for (size_t position = 0; position != SIZE_MAX; position = symbols[position].next)
    {
        size_t next = symbols[position].next;
        if ((pins && !pin_token(pins, text_offset + offsets[position], text_offset + (next == SIZE_MAX ? length : offsets[next]),
            output->count, error)) || !token_append(output, symbols[position].id, error))
            goto fail;
    }
    free(symbols);
    free(offsets);
    free(heap.items);
    return true;

fail:
    free(symbols);
    free(offsets);
    free(heap.items);
    return false;
}

static bool encode(const RtxTokenizer *tokenizer, const char *text, size_t length, const RtxByteSpan *spans, size_t span_count,
    const RtxByteSpan *literal_spans, size_t literal_count, bool image_markup, RtxImageTokens *images, size_t image_count,
    RtxTokens *tokens, RtxTokenPins *pins, size_t start_prefix_bytes, uint32_t *start_prefix_tokens, RtxError *error)
{
    if (start_prefix_tokens)
        *start_prefix_tokens = 0;
    if (pins)
    {
        pins->indices = NULL;
        pins->count = 0;
    }
    if (!tokens)
    {
        rtx_error(error, "Token output is required");
        return false;
    }
    tokens->ids = NULL;
    tokens->count = 0;
    if (span_count && (!spans || !pins))
    {
        rtx_error(error, "Tokenizer provenance requires spans and a pin output");
        return false;
    }
    for (size_t i = 0; i < span_count; ++i)
        if (spans[i].start >= spans[i].end || spans[i].end > length || (i && spans[i].start < spans[i - 1].start))
        {
            rtx_error(error, "Tokenizer provenance must contain nonempty, ordered spans within the input");
            return false;
        }
    for (size_t i = 0; i < literal_count; ++i)
        if (!literal_spans || literal_spans[i].start >= literal_spans[i].end || literal_spans[i].end > length ||
            (i && literal_spans[i].start < literal_spans[i - 1].end))
        {
            rtx_error(error, "Tokenizer literal annotations must contain nonempty, ordered, disjoint spans within the input");
            return false;
        }
    if (!tokenizer || (!text && length) || !valid_utf8(text, length))
    {
        rtx_error(error, "Tokenizer input must contain valid UTF-8");
        return false;
    }
    if (image_count && !images)
    {
        rtx_error(error, "Image token annotations are required");
        return false;
    }
    static const char image_marker[] = "<|image|>";
    if (image_count && (!tokenizer->vocabulary[255999].special || !tokenizer->vocabulary[258880].special ||
        !tokenizer->vocabulary[258882].special || strcmp(tokenizer->vocabulary[255999].piece, "<|image>") ||
        strcmp(tokenizer->vocabulary[258880].piece, image_marker) || strcmp(tokenizer->vocabulary[258882].piece, "<image|>")))
    {
        rtx_error(error, "Tokenizer does not have the Gemma 4 image tokens");
        return false;
    }
    for (size_t i = 0; i < image_count; ++i)
    {
        RtxByteSpan marker = images[i].marker;
        if (marker.end > length || marker.start > marker.end || marker.end - marker.start != sizeof(image_marker) - 1 ||
            (i && marker.start < images[i - 1].marker.end) || !images[i].count || images[i].count > RTX_IMAGE_MAX_TOKENS ||
            memcmp(text + marker.start, image_marker, sizeof(image_marker) - 1))
        {
            rtx_error(error, "Invalid Gemma 4 image token annotation");
            return false;
        }
    }

    TokenBuffer output = {0};
    PinBuffer retention = {.spans = spans, .count = span_count};
    PinBuffer *pinned = span_count ? &retention : NULL;
    size_t span_start = 0;
    size_t position = 0;
    size_t image_index = 0;
    size_t literal_index = 0;
    size_t prefix_count = 0;
    while (position < length)
    {
        if (image_index < image_count && images[image_index].marker.start == position)
        {
            RtxImageTokens *image = images + image_index++;
            if (!encode_span(tokenizer, text + span_start, position - span_start, span_start, &output, pinned, error))
                goto fail;
            if (output.count >= UINT32_MAX - image->count - 1)
            {
                rtx_error(error, "Image token indices are too large");
                goto fail;
            }
            image->start = (uint32_t)output.count + 1;
            for (uint32_t i = 0; i < image->count + 2; ++i)
                if (!pin_token(pinned, position, image->marker.end, output.count, error) ||
                    !token_append(&output, !i ? 255999 : i <= image->count ? 258880 : 258882, error))
                    goto fail;
            position = span_start = image->marker.end;
            continue;
        }
        uint32_t match = UINT32_MAX;
        size_t match_length = 0;
        if (tokenizer->added_initial[(unsigned char)text[position]])
            for (size_t i = 0; i < tokenizer->added_count; ++i)
            {
                uint32_t id = tokenizer->added[i];
                const Token *token = tokenizer->vocabulary + id;
                if (token->raw_length > match_length && token->raw_length <= length - position &&
                    !memcmp(text + position, token->raw, token->raw_length))
                {
                    match = id;
                    match_length = token->raw_length;
                }
            }
        if (match != UINT32_MAX && literal_index < literal_count)
            while (literal_index < literal_count && literal_spans[literal_index].end <= position)
                ++literal_index;
        if ((image_markup && (match == 255999 || match == 258880 || match == 258882)) ||
            (match != UINT32_MAX && literal_index < literal_count && literal_spans[literal_index].start < position + match_length))
        {
            /* Split the first character so BPE cannot reconstruct an added token from literal text. */
            position += utf8_width((const unsigned char *)text + position, length - position);
            if (!encode_span(tokenizer, text + span_start, position - span_start, span_start, &output, pinned, error))
                goto fail;
            span_start = position;
            continue;
        }
        if (match != UINT32_MAX)
        {
            if (!encode_span(tokenizer, text + span_start, position - span_start, span_start, &output, pinned, error) ||
                !pin_token(pinned, position, position + match_length, output.count, error) ||
                !token_append(&output, match, error))
                goto fail;
            if (start_prefix_bytes && position == start_prefix_bytes)
                prefix_count = output.count - 1;
            position += match_length;
            span_start = position;
        }
        else
            ++position;
    }
    if (length > span_start && !encode_span(tokenizer, text + span_start, length - span_start, span_start, &output, pinned, error))
        goto fail;
    tokens->ids = output.ids;
    tokens->count = output.count;
    if (start_prefix_tokens && prefix_count <= UINT32_MAX)
        *start_prefix_tokens = (uint32_t)prefix_count;
    if (pins)
    {
        pins->indices = retention.output.ids;
        pins->count = retention.output.count;
    }
    return true;

fail:
    free(output.ids);
    free(retention.output.ids);
    return false;
}

bool rtx_tokenizer_encode_pinned(const RtxTokenizer *tokenizer, const char *text, size_t length,
    const RtxByteSpan *spans, size_t span_count, RtxTokens *tokens, RtxTokenPins *pins, RtxError *error)
{
    return encode(tokenizer, text, length, spans, span_count, NULL, 0, false, NULL, 0, tokens, pins, 0, NULL, error);
}

bool rtx_tokenizer_encode_images(const RtxTokenizer *tokenizer, const char *text, size_t length,
    const RtxByteSpan *spans, size_t span_count, RtxImageTokens *images, size_t image_count, RtxTokens *tokens, RtxTokenPins *pins, RtxError *error)
{
    return rtx_tokenizer_encode_native(tokenizer, text, length, spans, span_count, NULL, 0, images, image_count, tokens, pins, error);
}

bool rtx_tokenizer_encode_native(const RtxTokenizer *tokenizer, const char *text, size_t length,
    const RtxByteSpan *spans, size_t span_count, const RtxByteSpan *literal_spans, size_t literal_count,
    RtxImageTokens *images, size_t image_count, RtxTokens *tokens, RtxTokenPins *pins, RtxError *error)
{
    return rtx_tokenizer_encode_native_prefix(tokenizer, text, length, spans, span_count, literal_spans, literal_count,
        images, image_count, tokens, pins, 0, NULL, error);
}

bool rtx_tokenizer_encode_native_prefix(const RtxTokenizer *tokenizer, const char *text, size_t length,
    const RtxByteSpan *spans, size_t span_count, const RtxByteSpan *literal_spans, size_t literal_count,
    RtxImageTokens *images, size_t image_count, RtxTokens *tokens, RtxTokenPins *pins,
    size_t start_prefix_bytes, uint32_t *start_prefix_tokens, RtxError *error)
{
    return encode(tokenizer, text, length, spans, span_count, literal_spans, literal_count, true, images, image_count,
        tokens, pins, start_prefix_bytes, start_prefix_tokens, error);
}

bool rtx_tokenizer_piece(const RtxTokenizer *tokenizer, uint32_t id, const char **bytes, size_t *length, bool *special, bool *fallback)
{
    if (!tokenizer || id >= tokenizer->vocabulary_count || !bytes || !length || !special || !fallback)
        return false;
    const Token *token = tokenizer->vocabulary + id;
    *bytes = token->piece;
    *length = token->piece_length;
    *special = token->special;
    *fallback = token->fallback;
    return true;
}

static void flush_fallback(char *text, size_t start, size_t *length)
{
    size_t count = *length - start;
    if (!valid_utf8(text + start, count))
    {
        *length = start;
        for (size_t i = 0; i < count; ++i)
        {
            memcpy(text + *length, "\xef\xbf\xbd", 3);
            *length += 3;
        }
    }
}

bool rtx_tokenizer_decode(const RtxTokenizer *tokenizer, const uint32_t *ids, size_t count, bool skip_special,
    char **text, size_t *length, RtxError *error)
{
    if (!text || !length)
    {
        rtx_error(error, "Decoded text output is required");
        return false;
    }
    *text = NULL;
    *length = 0;
    if (!tokenizer || (!ids && count))
    {
        rtx_error(error, "Invalid token sequence");
        return false;
    }
    size_t capacity = 1;
    for (size_t i = 0; i < count; ++i)
    {
        if (ids[i] >= tokenizer->vocabulary_count)
        {
            rtx_error(error, "Token ID %u is outside the vocabulary", ids[i]);
            return false;
        }
        const Token *token = tokenizer->vocabulary + ids[i];
        if (skip_special && token->special)
            continue;
        size_t bytes = token->fallback ? 3 : token->piece_length;
        if (bytes > SIZE_MAX - capacity)
        {
            rtx_error(error, "Decoded text is too large");
            return false;
        }
        capacity += bytes;
    }
    char *output = malloc(capacity);
    if (!output)
    {
        rtx_error(error, "Cannot allocate decoded text");
        return false;
    }
    size_t output_length = 0;
    size_t byte_start = SIZE_MAX;
    for (size_t i = 0; i < count; ++i)
    {
        const Token *token = tokenizer->vocabulary + ids[i];
        if (skip_special && token->special)
            continue;
        if (token->fallback)
        {
            if (byte_start == SIZE_MAX)
                byte_start = output_length;
            output[output_length++] = (char)token->byte;
        }
        else
        {
            if (byte_start != SIZE_MAX)
            {
                flush_fallback(output, byte_start, &output_length);
                byte_start = SIZE_MAX;
            }
            memcpy(output + output_length, token->piece, token->piece_length);
            output_length += token->piece_length;
        }
    }
    if (byte_start != SIZE_MAX)
        flush_fallback(output, byte_start, &output_length);
    output[output_length] = '\0';
    *text = output;
    *length = output_length;
    return true;
}

void rtx_tokens_free(RtxTokens *tokens)
{
    if (!tokens)
        return;
    free(tokens->ids);
    tokens->ids = NULL;
    tokens->count = 0;
}

void rtx_token_pins_free(RtxTokenPins *pins)
{
    if (!pins)
        return;
    free(pins->indices);
    pins->indices = NULL;
    pins->count = 0;
}
