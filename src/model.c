#define _POSIX_C_SOURCE 200809L
#define _FILE_OFFSET_BITS 64

#include "model.h"
#include "json.h"

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

typedef struct
{
    char *name;
    unsigned char *data;
    size_t size;
} RtxShard;

typedef struct
{
    size_t start;
    size_t end;
} RtxExtent;

struct RtxModel
{
    RtxTensor *tensors;
    size_t count;
    size_t capacity;
    RtxShard *shards;
    size_t shard_count;
};

static int compare_strings(const void *left, const void *right)
{
    return strcmp(*(const char *const *)left, *(const char *const *)right);
}

static int compare_tensors(const void *left, const void *right)
{
    return strcmp(((const RtxTensor *)left)->name, ((const RtxTensor *)right)->name);
}

static int compare_shards(const void *left, const void *right)
{
    return strcmp(((const RtxShard *)left)->name, ((const RtxShard *)right)->name);
}

static int compare_extents(const void *left, const void *right)
{
    const RtxExtent *a = left;
    const RtxExtent *b = right;
    if (a->start != b->start)
        return a->start < b->start ? -1 : 1;
    return a->end < b->end ? -1 : a->end != b->end;
}

static bool validate_json(json_val *value, unsigned int depth, RtxError *error)
{
    if (depth > 64)
    {
        rtx_error(error, "Model JSON nesting exceeds 64 levels");
        return false;
    }
    if (json_is_str(value) && strlen(json_get_str(value)) != json_get_len(value))
    {
        rtx_error(error, "Model JSON contains an embedded NUL character");
        return false;
    }
    if (json_is_arr(value))
    {
        size_t index;
        size_t count;
        json_val *item;
        json_arr_foreach(value, index, count, item)
            if (!validate_json(item, depth + 1, error))
                return false;
    }
    else if (json_is_obj(value))
    {
        size_t count = json_obj_size(value);
        size_t bytes;
        if (!rtx_size_mul(count, sizeof(const char *), &bytes))
        {
            rtx_error(error, "Model JSON object is too large");
            return false;
        }
        const char **keys = count == 0 ? NULL : malloc(bytes);
        if (count != 0 && keys == NULL)
        {
            rtx_error(error, "Cannot allocate model JSON validation storage");
            return false;
        }
        size_t index;
        size_t maximum;
        json_val *key;
        json_val *item;
        json_obj_foreach(value, index, maximum, key, item)
        {
            keys[index] = json_get_str(key);
            if (!validate_json(key, depth + 1, error) || !validate_json(item, depth + 1, error))
            {
                free(keys);
                return false;
            }
        }
        if (count > 1)
            qsort(keys, count, sizeof(*keys), compare_strings);
        for (size_t i = 1; i < count; ++i)
            if (strcmp(keys[i - 1], keys[i]) == 0)
            {
                rtx_error(error, "Duplicate model JSON key: %.200s", keys[i]);
                free(keys);
                return false;
            }
        free(keys);
    }
    return true;
}

static json_doc *parse_json(const void *data, size_t size, const char *name, RtxError *error)
{
    json_read_err detail;
    json_doc *doc = json_read_opts((char *)data, size, 0, NULL, &detail);
    if (doc == NULL)
    {
        rtx_error(error, "Invalid JSON in %.200s at byte %zu: %s", name, detail.pos, detail.msg);
        return NULL;
    }
    if (!json_is_obj(json_doc_get_root(doc)) || !validate_json(json_doc_get_root(doc), 0, error))
    {
        if (!json_is_obj(json_doc_get_root(doc)))
            rtx_error(error, "Expected a JSON object in %.200s", name);
        json_doc_free(doc);
        return NULL;
    }
    return doc;
}

static json_doc *read_json(int directory_fd, const char *filename, RtxError *error)
{
    int fd = openat(directory_fd, filename, O_RDONLY | O_CLOEXEC | O_NONBLOCK);
    if (fd == -1)
    {
        rtx_error(error, "Cannot open model metadata %s: %s", filename, strerror(errno));
        return NULL;
    }
    struct stat info;
    if (fstat(fd, &info) != 0 || !S_ISREG(info.st_mode) || info.st_size <= 0 || info.st_size > 1073741824)
    {
        close(fd);
        rtx_error(error, "Invalid or oversized model metadata %s", filename);
        return NULL;
    }
    FILE *file = fdopen(fd, "rb");
    if (file == NULL)
    {
        rtx_error(error, "Cannot read model metadata %s: %s", filename, strerror(errno));
        close(fd);
        return NULL;
    }
    size_t size = (size_t)info.st_size;
    char *data = malloc(size);
    json_doc *doc = NULL;
    if (data != NULL && fread(data, 1, size, file) == size)
        doc = parse_json(data, size, filename, error);
    else
        rtx_error(error, "Cannot read model metadata %s", filename);
    fclose(file);
    free(data);
    return doc;
}

static bool string_is(json_val *object, const char *name, const char *expected, bool optional)
{
    json_val *value = json_obj_get(object, name);
    return value == NULL ? optional : json_is_str(value) && strcmp(json_get_str(value), expected) == 0;
}

static bool uint_is(json_val *object, const char *name, uint64_t expected, bool optional)
{
    json_val *value = json_obj_get(object, name);
    return value == NULL ? optional : json_is_uint(value) && json_get_uint(value) == expected;
}

static bool number_is(json_val *object, const char *name, double expected, bool optional)
{
    json_val *value = json_obj_get(object, name);
    return value == NULL ? optional : json_is_num(value) && json_get_num(value) == expected;
}

static bool bool_is(json_val *object, const char *name, bool expected, bool optional)
{
    json_val *value = json_obj_get(object, name);
    return value == NULL ? optional : json_is_bool(value) && json_get_bool(value) == expected;
}

static bool null_or_absent(json_val *object, const char *name)
{
    json_val *value = json_obj_get(object, name);
    return value == NULL || json_is_null(value);
}

static bool zero_or_null(json_val *object, const char *name)
{
    return null_or_absent(object, name) || uint_is(object, name, 0, false);
}

static bool empty_object_or_absent(json_val *object, const char *name)
{
    json_val *value = json_obj_get(object, name);
    return value == NULL || (json_is_obj(value) && json_obj_size(value) == 0);
}

static bool string_array_is(json_val *array, const char *const *strings, size_t count)
{
    if (!json_is_arr(array) || json_arr_size(array) != count)
        return false;
    for (size_t i = 0; i < count; ++i)
    {
        json_val *value = json_arr_get(array, i);
        if (!json_is_str(value) || strcmp(json_get_str(value), strings[i]) != 0)
            return false;
    }
    return true;
}

static bool quantization_args_valid(json_val *args, bool dynamic)
{
    return json_is_obj(args) && string_is(args, "type", "float", false) && uint_is(args, "num_bits", 8, false)
        && string_is(args, "strategy", dynamic ? "token" : "channel", false) && bool_is(args, "dynamic", dynamic, !dynamic)
        && bool_is(args, "symmetric", true, true) && null_or_absent(args, "group_size") && null_or_absent(args, "block_structure")
        && null_or_absent(args, "actorder") && null_or_absent(args, "scale_dtype") && null_or_absent(args, "zp_dtype");
}

static bool rope_config_valid(json_val *text)
{
    json_val *rope = json_obj_get(text, "rope_parameters");
    json_val *full = json_obj_get(rope, "full_attention");
    json_val *sliding = json_obj_get(rope, "sliding_attention");
    return json_is_obj(rope) && json_is_obj(full) && json_is_obj(sliding)
        && string_is(full, "rope_type", "proportional", false) && number_is(full, "rope_theta", 1000000.0, false)
        && number_is(full, "partial_rotary_factor", 0.25, false) && string_is(sliding, "rope_type", "default", false)
        && number_is(sliding, "rope_theta", 10000.0, false) && number_is(sliding, "partial_rotary_factor", 1.0, true);
}

static bool validate_config(json_val *root, RtxError *error)
{
    const char *architectures[] = {"Gemma4ForConditionalGeneration"};
    json_val *text = json_obj_get(root, "text_config");
    if (!string_is(root, "model_type", "gemma4", false)
        || !string_array_is(json_obj_get(root, "architectures"), architectures, 1)
        || !string_is(root, "dtype", "bfloat16", true) || !bool_is(root, "tie_word_embeddings", true, true)
        || !json_is_obj(text) || !string_is(text, "model_type", "gemma4_text", false))
        goto architecture_error;

    static const struct
    {
        const char *name;
        uint64_t value;
        bool optional;
    } integers[] = {
        {"hidden_size", 5376, false}, {"num_hidden_layers", 60, false}, {"intermediate_size", 21504, false},
        {"num_attention_heads", 32, false}, {"num_key_value_heads", 16, false}, {"num_global_key_value_heads", 4, false},
        {"head_dim", 256, false}, {"global_head_dim", 512, false}, {"sliding_window", 1024, false},
        {"max_position_embeddings", 262144, false}, {"vocab_size", 262144, false},
        {"hidden_size_per_layer_input", 0, false}, {"num_kv_shared_layers", 0, true}
    };
    for (size_t i = 0; i < sizeof(integers) / sizeof(integers[0]); ++i)
        if (!uint_is(text, integers[i].name, integers[i].value, integers[i].optional))
        {
            rtx_error(error, "Unsupported Gemma4 text configuration: %s must be %llu", integers[i].name,
                (unsigned long long)integers[i].value);
            return false;
        }
    if (!bool_is(text, "attention_k_eq_v", true, false) || !bool_is(text, "attention_bias", false, true)
        || !bool_is(text, "enable_moe_block", false, true) || !bool_is(text, "use_double_wide_mlp", false, true)
        || !bool_is(text, "tie_word_embeddings", true, true) || !zero_or_null(text, "num_experts")
        || !zero_or_null(text, "expert_intermediate_size") || !zero_or_null(text, "top_k_experts")
        || !string_is(text, "hidden_activation", "gelu_pytorch_tanh", false)
        || !string_is(text, "dtype", "bfloat16", true) || !string_is(text, "use_bidirectional_attention", "vision", true)
        || !number_is(text, "attention_dropout", 0.0, true) || !number_is(text, "rms_norm_eps", 0.000001, false)
        || !number_is(text, "final_logit_softcapping", 30.0, false))
        goto architecture_error;

    json_val *layers = json_obj_get(text, "layer_types");
    if (!json_is_arr(layers) || json_arr_size(layers) != 60)
        goto architecture_error;
    for (size_t i = 0; i < 60; ++i)
    {
        json_val *layer = json_arr_get(layers, i);
        const char *expected = i % 6 == 5 ? "full_attention" : "sliding_attention";
        if (!json_is_str(layer) || strcmp(json_get_str(layer), expected) != 0)
            goto architecture_error;
    }
    if (!rope_config_valid(text))
        goto architecture_error;

    json_val *quantization = json_obj_get(root, "quantization_config");
    json_val *groups = json_obj_get(quantization, "config_groups");
    json_val *group = json_obj_get(groups, "FP8_DYNAMIC");
    const char *targets[] = {"Linear"};
    if (!json_is_obj(quantization) || !string_is(quantization, "quant_method", "compressed-tensors", false)
        || !string_is(quantization, "format", "float-quantized", false)
        || !string_is(quantization, "quantization_status", "compressed", false)
        || !null_or_absent(quantization, "kv_cache_scheme") || !empty_object_or_absent(quantization, "transform_config")
        || !json_is_obj(groups) || json_obj_size(groups) != 1 || !json_is_obj(group)
        || !string_is(group, "format", "float-quantized", false)
        || !quantization_args_valid(json_obj_get(group, "weights"), false)
        || !quantization_args_valid(json_obj_get(group, "input_activations"), true)
        || !null_or_absent(group, "output_activations") || !string_array_is(json_obj_get(group, "targets"), targets, 1))
        goto quantization_error;

    json_val *ignore = json_obj_get(quantization, "ignore");
    const char *ignored[] = {"re:.*vision.*", "lm_head", "re:.*embed_tokens.*"};
    if (!json_is_arr(ignore) || json_arr_size(ignore) != 3)
        goto quantization_error;
    for (size_t i = 0; i < 3; ++i)
    {
        bool found = false;
        for (size_t j = 0; j < 3; ++j)
        {
            json_val *item = json_arr_get(ignore, j);
            if (json_is_str(item) && strcmp(json_get_str(item), ignored[i]) == 0)
                found = true;
        }
        if (!found)
            goto quantization_error;
    }
    return true;

architecture_error:
    rtx_error(error, "Unsupported model: expected dense Gemma4 31B with the published text architecture");
    return false;
quantization_error:
    rtx_error(error, "Unsupported quantization: expected compressed-tensors FP8_DYNAMIC channel weights and token inputs");
    return false;
}

static bool validate_assistant_config(json_val *root, RtxError *error)
{
    const char *architectures[] = {"Gemma4AssistantForCausalLM"};
    const char *layers[] = {"sliding_attention", "sliding_attention", "sliding_attention", "full_attention"};
    json_val *text = json_obj_get(root, "text_config");
    if (!string_is(root, "model_type", "gemma4_assistant", false)
        || !string_array_is(json_obj_get(root, "architectures"), architectures, 1)
        || !string_is(root, "dtype", "bfloat16", false) || !bool_is(root, "tie_word_embeddings", true, false)
        || !uint_is(root, "backbone_hidden_size", 5376, false) || !bool_is(root, "use_ordered_embeddings", false, false)
        || !null_or_absent(root, "quantization_config") || !json_is_obj(text)
        || !string_is(text, "model_type", "gemma4_text", false))
        goto invalid;

    static const struct
    {
        const char *name;
        uint64_t value;
    } integers[] = {
        {"hidden_size", 1024}, {"num_hidden_layers", 4}, {"intermediate_size", 8192},
        {"num_attention_heads", 32}, {"num_key_value_heads", 16}, {"num_global_key_value_heads", 4},
        {"head_dim", 256}, {"global_head_dim", 512}, {"sliding_window", 1024},
        {"max_position_embeddings", 262144}, {"vocab_size", 262144},
        {"hidden_size_per_layer_input", 0}, {"num_kv_shared_layers", 4}, {"vocab_size_per_layer_input", 0}
    };
    for (size_t i = 0; i < sizeof(integers) / sizeof(integers[0]); ++i)
        if (!uint_is(text, integers[i].name, integers[i].value, false))
            goto invalid;
    if (!bool_is(text, "attention_k_eq_v", true, false) || !bool_is(text, "attention_bias", false, false)
        || !bool_is(text, "enable_moe_block", false, false) || !bool_is(text, "use_double_wide_mlp", false, false)
        || !bool_is(text, "tie_word_embeddings", true, false) || !string_is(text, "dtype", "bfloat16", false)
        || !zero_or_null(text, "num_experts") || !zero_or_null(text, "expert_intermediate_size")
        || !zero_or_null(text, "moe_intermediate_size") || !zero_or_null(text, "top_k_experts")
        || !string_is(text, "hidden_activation", "gelu_pytorch_tanh", false)
        || !number_is(text, "attention_dropout", 0.0, false) || !number_is(text, "rms_norm_eps", 0.000001, false)
        || !json_is_null(json_obj_get(text, "final_logit_softcapping"))
        || !json_is_null(json_obj_get(text, "use_bidirectional_attention"))
        || !null_or_absent(text, "quantization_config") || !null_or_absent(text, "rope_scaling")
        || !empty_object_or_absent(text, "per_layer_config")
        || !string_array_is(json_obj_get(text, "layer_types"), layers, 4) || !rope_config_valid(text)
        || !number_is(json_obj_get(json_obj_get(text, "rope_parameters"), "full_attention"), "factor", 1.0, true))
        goto invalid;
    return true;

invalid:
    rtx_error(error, "Unsupported assistant: expected the BF16 Gemma4 31B IT four-layer Q-only assistant");
    return false;
}

static bool assistant_tensor_valid(const RtxModel *model, const char *name, size_t rows, size_t columns, RtxError *error)
{
    const RtxTensor *tensor = rtx_model_tensor(model, name);
    if (tensor == NULL || tensor->dtype != RTX_DTYPE_BF16 || tensor->rank != (columns == 0 ? 1U : 2U)
        || tensor->shape[0] != rows || (columns != 0 && tensor->shape[1] != columns))
    {
        rtx_error(error, "Missing or incompatible BF16 assistant tensor: %.200s", name);
        return false;
    }
    return true;
}

static bool validate_assistant_tensors(const RtxModel *model, RtxError *error)
{
    if (model->count != 48)
    {
        rtx_error(error, "The Gemma4 assistant must contain exactly 48 BF16 tensors");
        return false;
    }
    if (!assistant_tensor_valid(model, "model.embed_tokens.weight", 262144, 1024, error)
        || !assistant_tensor_valid(model, "model.norm.weight", 1024, 0, error)
        || !assistant_tensor_valid(model, "pre_projection.weight", 1024, 10752, error)
        || !assistant_tensor_valid(model, "post_projection.weight", 5376, 1024, error))
        return false;

    static const struct
    {
        const char *suffix;
        size_t rows;
        size_t columns;
    } shared[] = {
        {"input_layernorm.weight", 1024, 0}, {"post_attention_layernorm.weight", 1024, 0},
        {"pre_feedforward_layernorm.weight", 1024, 0}, {"post_feedforward_layernorm.weight", 1024, 0},
        {"layer_scalar", 1, 0}, {"mlp.gate_proj.weight", 8192, 1024},
        {"mlp.up_proj.weight", 8192, 1024}, {"mlp.down_proj.weight", 1024, 8192}
    };
    for (size_t layer = 0; layer < 4; ++layer)
    {
        char name[128];
        for (size_t i = 0; i < sizeof(shared) / sizeof(shared[0]); ++i)
        {
            snprintf(name, sizeof(name), "model.layers.%zu.%s", layer, shared[i].suffix);
            if (!assistant_tensor_valid(model, name, shared[i].rows, shared[i].columns, error))
                return false;
        }
        size_t dim = layer == 3 ? 512 : 256;
        snprintf(name, sizeof(name), "model.layers.%zu.self_attn.q_norm.weight", layer);
        if (!assistant_tensor_valid(model, name, dim, 0, error))
            return false;
        snprintf(name, sizeof(name), "model.layers.%zu.self_attn.q_proj.weight", layer);
        if (!assistant_tensor_valid(model, name, dim * 32, 1024, error))
            return false;
        snprintf(name, sizeof(name), "model.layers.%zu.self_attn.o_proj.weight", layer);
        if (!assistant_tensor_valid(model, name, 1024, dim * 32, error))
            return false;
    }
    return true;
}

static bool shard_name_valid(const char *name)
{
    size_t length = strlen(name);
    return length > 12 && strcmp(name + length - 12, ".safetensors") == 0
        && strpbrk(name, "/\\:") == NULL;
}

static bool append_tensor(RtxModel *model, const char *name, json_val *record, const unsigned char *data,
    size_t data_size, RtxExtent *extent, RtxError *error)
{
    if (name[0] == '\0' || !json_is_obj(record))
    {
        rtx_error(error, "Invalid safetensors record: %.200s", name);
        return false;
    }
    json_val *dtype = json_obj_get(record, "dtype");
    json_val *shape = json_obj_get(record, "shape");
    json_val *offsets = json_obj_get(record, "data_offsets");
    RtxTensor tensor = {0};
    size_t element_size;
    if (json_is_str(dtype) && strcmp(json_get_str(dtype), "BF16") == 0)
    {
        tensor.dtype = RTX_DTYPE_BF16;
        element_size = 2;
    }
    else if (json_is_str(dtype) && strcmp(json_get_str(dtype), "F8_E4M3") == 0)
    {
        tensor.dtype = RTX_DTYPE_FP8_E4M3;
        element_size = 1;
    }
    else
    {
        rtx_error(error, "Unsupported tensor dtype: %.200s", name);
        return false;
    }
    if (!json_is_arr(shape) || json_arr_size(shape) > 4 || !json_is_arr(offsets) || json_arr_size(offsets) != 2)
        goto invalid_extent;
    tensor.rank = json_arr_size(shape);
    tensor.size = element_size;
    for (size_t i = 0; i < tensor.rank; ++i)
    {
        json_val *dimension = json_arr_get(shape, i);
        if (!json_is_uint(dimension) || json_get_uint(dimension) > SIZE_MAX)
            goto invalid_extent;
        tensor.shape[i] = (size_t)json_get_uint(dimension);
        if (!rtx_size_mul(tensor.size, tensor.shape[i], &tensor.size))
            goto invalid_extent;
    }
    json_val *start = json_arr_get(offsets, 0);
    json_val *end = json_arr_get(offsets, 1);
    if (!json_is_uint(start) || !json_is_uint(end)
        || json_get_uint(start) > SIZE_MAX || json_get_uint(end) > SIZE_MAX)
        goto invalid_extent;
    extent->start = (size_t)json_get_uint(start);
    extent->end = (size_t)json_get_uint(end);
    if (extent->start > extent->end || extent->end > data_size || extent->end - extent->start != tensor.size)
        goto invalid_extent;
    tensor.data = data + extent->start;
    if (model->count == model->capacity)
    {
        size_t capacity = model->capacity == 0 ? 256 : model->capacity * 2;
        size_t bytes;
        if (capacity < model->capacity || !rtx_size_mul(capacity, sizeof(*model->tensors), &bytes))
        {
            rtx_error(error, "Too many model tensors");
            return false;
        }
        RtxTensor *tensors = realloc(model->tensors, bytes);
        if (tensors == NULL)
        {
            rtx_error(error, "Cannot allocate model tensor descriptors");
            return false;
        }
        model->tensors = tensors;
        model->capacity = capacity;
    }
    tensor.name = strdup(name);
    if (tensor.name == NULL)
    {
        rtx_error(error, "Cannot allocate model tensor name");
        return false;
    }
    model->tensors[model->count++] = tensor;
    return true;

invalid_extent:
    rtx_error(error, "Invalid shape or data extent for tensor: %.200s", name);
    return false;
}

static bool load_shard(RtxModel *model, RtxShard *shard, int directory_fd, json_val *weight_map, RtxError *error)
{
    int descriptor = openat(directory_fd, shard->name, O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
    if (descriptor == -1)
    {
        rtx_error(error, "Cannot open model shard %.200s: %s", shard->name, strerror(errno));
        return false;
    }
    struct stat info;
    if (fstat(descriptor, &info) != 0)
    {
        rtx_error(error, "Cannot stat model shard %.200s: %s", shard->name, strerror(errno));
        close(descriptor);
        return false;
    }
    if (!S_ISREG(info.st_mode) || info.st_size < 8 || (uintmax_t)info.st_size > SIZE_MAX)
    {
        rtx_error(error, "Invalid model shard size or file type: %.200s", shard->name);
        close(descriptor);
        return false;
    }
    shard->size = (size_t)info.st_size;
    void *mapping = mmap(NULL, shard->size, PROT_READ, MAP_PRIVATE, descriptor, 0);
    int saved_errno = errno;
    close(descriptor);
    if (mapping == MAP_FAILED)
    {
        rtx_error(error, "Cannot map model shard %.200s: %s", shard->name, strerror(saved_errno));
        return false;
    }
    shard->data = mapping;
    uint64_t header_size = 0;
    for (size_t i = 0; i < 8; ++i)
        header_size |= (uint64_t)shard->data[i] << (8 * i);
    if (header_size == 0 || header_size > 100000000 || header_size > shard->size - 8 || shard->data[8] != '{')
    {
        rtx_error(error, "Invalid safetensors header length or prefix: %.200s", shard->name);
        return false;
    }
    json_doc *header = parse_json(shard->data + 8, (size_t)header_size, shard->name, error);
    if (header == NULL)
        return false;
    json_val *root = json_doc_get_root(header);
    size_t bytes;
    if (!rtx_size_mul(json_obj_size(root), sizeof(RtxExtent), &bytes))
    {
        rtx_error(error, "Safetensors header has too many tensors: %.200s", shard->name);
        json_doc_free(header);
        return false;
    }
    RtxExtent *extents = bytes == 0 ? NULL : malloc(bytes);
    if (bytes != 0 && extents == NULL)
    {
        rtx_error(error, "Cannot allocate tensor extent validation storage");
        json_doc_free(header);
        return false;
    }
    size_t base = 8 + (size_t)header_size;
    size_t data_size = shard->size - base;
    size_t extent_count = 0;
    size_t index;
    size_t count;
    json_val *key;
    json_val *record;
    bool valid = false;
    json_obj_foreach(root, index, count, key, record)
    {
        const char *name = json_get_str(key);
        if (strcmp(name, "__metadata__") == 0)
            continue;
        json_val *binding = json_obj_get(weight_map, name);
        if (binding != NULL && strcmp(json_get_str(binding), shard->name) != 0)
        {
            rtx_error(error, "Tensor index names another shard for %.200s", name);
            goto cleanup;
        }
        if (!append_tensor(model, name, record, shard->data + base, data_size, &extents[extent_count], error))
            goto cleanup;
        ++extent_count;
    }
    if (extent_count > 1)
        qsort(extents, extent_count, sizeof(*extents), compare_extents);
    size_t previous_end = 0;
    for (size_t i = 0; i < extent_count; ++i)
    {
        if (extents[i].start != previous_end)
        {
            rtx_error(error, "Overlapping or unindexed tensor data in %.200s", shard->name);
            goto cleanup;
        }
        previous_end = extents[i].end;
    }
    if (previous_end != data_size)
    {
        rtx_error(error, "Unindexed trailing tensor data in %.200s", shard->name);
        goto cleanup;
    }
    valid = true;

cleanup:
    free(extents);
    json_doc_free(header);
    return valid;
}

static RtxModel *open_model(const char *directory, bool assistant, RtxError *error)
{
    if (directory == NULL || directory[0] == '\0')
    {
        rtx_error(error, "A model directory is required");
        return NULL;
    }
    int directory_fd = open(directory, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
    if (directory_fd == -1)
    {
        rtx_error(error, "Cannot open model directory: %s", strerror(errno));
        return NULL;
    }
    json_doc *config = read_json(directory_fd, "config.json", error);
    if (config == NULL)
    {
        close(directory_fd);
        return NULL;
    }
    bool config_valid = assistant ? validate_assistant_config(json_doc_get_root(config), error)
        : validate_config(json_doc_get_root(config), error);
    json_doc_free(config);
    if (!config_valid)
    {
        close(directory_fd);
        return NULL;
    }
    bool single_file = false;
    if (assistant)
    {
        struct stat info;
        if (fstatat(directory_fd, "model.safetensors.index.json", &info, AT_SYMLINK_NOFOLLOW) != 0)
        {
            if (errno != ENOENT)
            {
                rtx_error(error, "Cannot inspect assistant index: %s", strerror(errno));
                close(directory_fd);
                return NULL;
            }
            single_file = true;
        }
        else if (!S_ISREG(info.st_mode))
        {
            rtx_error(error, "The assistant index must be a regular file");
            close(directory_fd);
            return NULL;
        }
    }
    json_doc *index_doc = single_file ? NULL : read_json(directory_fd, "model.safetensors.index.json", error);
    json_val *weight_map = index_doc == NULL ? NULL : json_obj_get(json_doc_get_root(index_doc), "weight_map");
    RtxModel *model = calloc(1, sizeof(*model));
    if (!single_file && (index_doc == NULL || !json_is_obj(weight_map) || json_obj_size(weight_map) == 0
        || (assistant && json_obj_size(weight_map) != 48)))
    {
        if (index_doc != NULL)
            rtx_error(error, "The model safetensors index has an invalid weight_map");
        goto failure;
    }
    if (model == NULL)
    {
        rtx_error(error, "Cannot allocate model loader");
        goto failure;
    }
    size_t shard_bytes;
    if (!rtx_size_mul(single_file ? 1 : json_obj_size(weight_map), sizeof(*model->shards), &shard_bytes)
        || (model->shards = calloc(1, shard_bytes)) == NULL)
    {
        rtx_error(error, "Cannot allocate model shard descriptors");
        goto failure;
    }
    size_t index;
    size_t count;
    json_val *key;
    json_val *value;
    if (single_file)
    {
        model->shards[0].name = strdup("model.safetensors");
        if (model->shards[0].name == NULL)
        {
            rtx_error(error, "Cannot allocate model shard name");
            goto failure;
        }
        model->shard_count = 1;
    }
    json_obj_foreach(weight_map, index, count, key, value)
    {
        const char *name = json_get_str(key);
        const char *filename = json_get_str(value);
        if (name[0] == '\0' || strcmp(name, "__metadata__") == 0 || filename == NULL || !shard_name_valid(filename))
        {
            rtx_error(error, "Invalid tensor name or unsafe shard path in model index: %.200s", name);
            goto failure;
        }
        bool found = false;
        for (size_t i = 0; i < model->shard_count; ++i)
            if (strcmp(model->shards[i].name, filename) == 0)
                found = true;
        if (found)
            continue;
        char *copy = strdup(filename);
        if (copy == NULL)
        {
            rtx_error(error, "Cannot allocate model shard name");
            goto failure;
        }
        model->shards[model->shard_count++].name = copy;
    }
    for (size_t i = 0; i < model->shard_count; ++i)
        if (!load_shard(model, &model->shards[i], directory_fd, weight_map, error))
            goto failure;
    close(directory_fd);
    directory_fd = -1;
    if (model->count > 1)
        qsort(model->tensors, model->count, sizeof(*model->tensors), compare_tensors);
    for (size_t i = 1; i < model->count; ++i)
        if (strcmp(model->tensors[i - 1].name, model->tensors[i].name) == 0)
        {
            rtx_error(error, "Duplicate model tensor: %.200s", model->tensors[i].name);
            goto failure;
        }
    json_obj_foreach(weight_map, index, count, key, value)
        if (rtx_model_tensor(model, json_get_str(key)) == NULL)
        {
            rtx_error(error, "Indexed tensor is missing from its shard: %.200s", json_get_str(key));
            goto failure;
        }
    if (assistant && !validate_assistant_tensors(model, error))
        goto failure;
    if (model->shard_count > 1)
        qsort(model->shards, model->shard_count, sizeof(*model->shards), compare_shards);
    json_doc_free(index_doc);
    return model;

failure:
    if (directory_fd != -1)
        close(directory_fd);
    json_doc_free(index_doc);
    rtx_model_close(model);
    return NULL;
}

RtxModel *rtx_model_open(const char *directory, RtxError *error)
{
    return open_model(directory, false, error);
}

RtxModel *rtx_model_open_assistant(const char *directory, RtxError *error)
{
    return open_model(directory, true, error);
}

void rtx_model_close(RtxModel *model)
{
    if (model == NULL)
        return;
    for (size_t i = 0; i < model->count; ++i)
        free((char *)model->tensors[i].name);
    for (size_t i = 0; i < model->shard_count; ++i)
    {
        if (model->shards[i].data != NULL)
            munmap(model->shards[i].data, model->shards[i].size);
        free(model->shards[i].name);
    }
    free(model->shards);
    free(model->tensors);
    free(model);
}

const RtxTensor *rtx_model_tensor(const RtxModel *model, const char *name)
{
    if (model == NULL || name == NULL)
        return NULL;
    size_t left = 0;
    size_t right = model->count;
    while (left < right)
    {
        size_t middle = left + (right - left) / 2;
        int comparison = strcmp(name, model->tensors[middle].name);
        if (comparison == 0)
            return &model->tensors[middle];
        if (comparison < 0)
            right = middle;
        else
            left = middle + 1;
    }
    return NULL;
}

size_t rtx_model_shard_count(const RtxModel *model)
{
    return model == NULL ? 0 : model->shard_count;
}

const void *rtx_model_shard_at(const RtxModel *model, size_t index, const char **name, size_t *size)
{
    if (model == NULL || index >= model->shard_count)
        return NULL;
    const RtxShard *shard = &model->shards[index];
    *name = shard->name;
    *size = shard->size;
    return shard->data;
}
