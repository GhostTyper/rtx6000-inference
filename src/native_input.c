#define _POSIX_C_SOURCE 200809L
#include "native_input.h"

#include "chat.h"
#include "tools.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

static bool native_invalid(const char **param, const char *field, RtxError *error, const char *message)
{
    *param = field;
    rtx_error(error, "%s", message);
    return false;
}

static bool native_fields(json_val *object, const char *const *fields, size_t count)
{
    if (!json_is_obj(object) || json_obj_size(object) > count)
        return false;
    unsigned seen = 0;
    json_obj_iter iterator = json_obj_iter_with(object);
    json_val *key;
    while ((key = json_obj_iter_next(&iterator)))
    {
        size_t i = 0;
        while (i < count && !json_equals_str(key, fields[i]))
            ++i;
        if (i == count || (seen & (1u << i)))
            return false;
        seen |= 1u << i;
    }
    return true;
}

static json_mut_val *native_message(json_mut_doc *doc, json_mut_val *messages, const char *role, json_val *content)
{
    json_mut_val *message = json_mut_obj(doc);
    return message && json_mut_obj_add_str(doc, message, "role", role) &&
        json_mut_obj_add_val(doc, message, "content", content) && json_mut_arr_append(messages, message) ? message : NULL;
}

static bool native_append(json_mut_val *target, const json_val *source, size_t first)
{
    for (size_t i = first; i < json_arr_size(source); ++i)
        if (!json_mut_arr_append(target, json_arr_get(source, i)))
            return false;
    return true;
}

static json_mut_val *native_assistant(json_mut_doc *doc, json_mut_val *messages, json_mut_val *parts)
{
    json_mut_val *message = native_message(doc, messages, "assistant", json_mut_null(doc));
    json_mut_val *first = json_mut_arr(doc);
    return message && first && json_mut_arr_append(parts, first) &&
        json_mut_obj_add_val(doc, message, "native_parts", parts) ? message : NULL;
}

static bool native_call(json_mut_doc *doc, json_mut_val *calls, json_val *name, json_val *arguments)
{
    char id[32];
    int length = snprintf(id, sizeof(id), "%zu", json_arr_size(calls));
    json_mut_val *call = json_mut_obj(doc);
    json_mut_val *function = json_mut_obj(doc);
    return length > 0 && (size_t)length < sizeof(id) && call && function &&
        json_mut_obj_add_strncpy(doc, call, "id", id, (size_t)length) && json_mut_obj_add_str(doc, call, "type", "function") &&
        json_mut_obj_add_val(doc, call, "function", function) && json_mut_obj_add_val(doc, function, "name", name) &&
        json_mut_obj_add_val(doc, function, "arguments", arguments) && json_mut_arr_append(calls, call);
}

static bool native_limit(json_val *limit)
{
    return !limit || (json_is_uint(limit) && json_get_uint(limit) >= 64 && json_get_uint(limit) <= 262144);
}

static bool native_options(RtxNativeInput *input, json_val *root, bool continuation, const char **param, RtxError *error)
{
    static const char *const fields[] = {"max_tokens", "reasoning"};
    json_val *options = json_obj_get(root, "options");
    json_val *reasoning = json_obj_get(options, "reasoning");
    json_val *limit = json_obj_get(options, "max_tokens");
    if (options && !native_fields(options, fields, 2))
        return native_invalid(param, "options", error, "options must contain only distinct max_tokens and reasoning fields.");
    if (reasoning && continuation)
        return native_invalid(param, "options.reasoning", error, "options.reasoning may be set only when starting a conversation.");
    if (reasoning && !json_is_bool(reasoning))
        return native_invalid(param, "options.reasoning", error, "options.reasoning must be a boolean.");
    if (!native_limit(limit))
        return native_invalid(param, "options.max_tokens", error, "options.max_tokens must be an integer from 64 through 262144.");
    input->reasoning = json_get_bool(reasoning);
    input->options.max_tokens = (size_t)json_get_uint(limit);
    input->options.temperature = 0.0f;
    input->options.top_p = 1.0f;
    input->options.top_k = 1;
    return true;
}

static bool native_definitions(RtxNativeInput *input, json_val *tools, const char **param, RtxError *error)
{
    if (tools && !json_is_arr(tools))
        return native_invalid(param, "tools", error, "tools must be an array of function definitions.");
    if (json_arr_size(tools) && !input->reasoning)
    {
        *param = "options.reasoning";
        rtx_error(error, "The request defines %zu tools. Set options.reasoning to true when starting the conversation or remove the tool definitions.",
            json_arr_size(tools));
        return false;
    }
    json_mut_doc *doc = input->document;
    input->tools = json_mut_arr(doc);
    if (!input->tools)
        return false;
    for (size_t i = 0; i < json_arr_size(tools); ++i)
    {
        static const char *const fields[] = {"name", "description", "parameters"};
        json_val *definition = json_arr_get(tools, i);
        if (!native_fields(definition, fields, 3))
        {
            *param = "tools";
            rtx_error(error, "tools[%zu] must be a function definition with distinct name, description and parameters fields.", i);
            return false;
        }
        json_mut_val *tool = json_mut_obj(doc);
        if (!tool || !json_mut_obj_add_str(doc, tool, "type", "function") ||
            !json_mut_obj_add_val(doc, tool, "function", json_val_mut_copy(doc, definition)) || !json_mut_arr_append(input->tools, tool))
            return false;
    }
    if (json_arr_size(tools) && !rtx_chat_validate_tools(input->tools, error))
    {
        *param = "tools";
        return false;
    }
    return true;
}

static bool native_user(json_mut_doc *doc, json_mut_val *messages, json_val *text, json_val *images,
    RtxNativeImageSource *sources, size_t *source_count, const char **param, RtxError *error)
{
    size_t message_count = json_arr_size(messages);
    if (message_count && json_equals_str(json_obj_get(json_arr_get(messages, message_count - 1), "role"), "user") &&
        !native_assistant(doc, messages, json_mut_arr(doc)))
        return false;
    size_t count = json_arr_size(images);
    if (!count)
        return native_message(doc, messages, "user", text) != NULL;
    if (count > RTX_IMAGE_MAX_COUNT - *source_count)
        return native_invalid(param, "images", error, "A request may contain at most 32 images including history.");
    json_mut_val *content = json_mut_arr(doc);
    if (!content || !native_message(doc, messages, "user", content))
        return false;
    for (size_t i = 0; i < count; ++i)
    {
        static const char *const fields[] = {"mime", "filename", "data"};
        json_val *image = json_arr_get(images, i);
        json_val *mime = json_obj_get(image, "mime");
        json_val *filename = json_obj_get(image, "filename");
        json_val *data = json_obj_get(image, "data");
        size_t data_length = json_get_len(data);
        const char *media_type = NULL;
        static const char *const types[] = {"image/jpeg", "image/png", "image/webp"};
        if (json_is_str(mime))
            for (size_t j = 0; j < sizeof(types) / sizeof(types[0]); ++j)
            {
                const char *label = json_get_len(mime) == strlen(types[j]) ? types[j] : types[j] + 6;
                if (json_get_len(mime) == strlen(label) && !strncasecmp(json_get_str(mime), label, strlen(label)))
                {
                    media_type = types[j];
                    break;
                }
            }
        if (!native_fields(image, fields, 3) || !media_type || !json_is_str(filename) || !json_get_len(filename) ||
            memchr(json_get_str(filename), 0, json_get_len(filename)) || !json_is_str(data) || !data_length)
        {
            *param = "images";
            rtx_error(error, "images[%zu] must contain a supported image MIME type, a filename, and nonempty base64 data of at most 32 MiB decoded.", i);
            return false;
        }
        if (data_length > ((RTX_IMAGE_FILE_LIMIT + 2) / 3) * 4)
        {
            error->http_status = 413;
            return native_invalid(param, "images", error, "Images may contain at most 32 MiB of decoded data each.");
        }
        sources[(*source_count)++] = (RtxNativeImageSource){.data = json_get_str(data), .length = data_length, .mime = media_type};
        /* The renderer only needs a marker for each source. */
        json_mut_val *part = json_mut_obj(doc);
        json_mut_val *address = json_mut_obj(doc);
        if (!part || !address || !json_mut_obj_add_str(doc, part, "type", "image_url") ||
            !json_mut_obj_add_val(doc, part, "image_url", address) || !json_mut_obj_add_str(doc, address, "url", media_type) ||
            !json_mut_arr_append(content, part))
            return false;
    }
    if (text)
    {
        json_mut_val *part = json_mut_obj(doc);
        if (!part || !json_mut_obj_add_str(doc, part, "type", "text") || !json_mut_obj_add_val(doc, part, "text", text) ||
            !json_mut_arr_append(content, part))
            return false;
    }
    return true;
}

static bool native_results(json_mut_doc *doc, json_mut_val *messages, json_val *calls, json_val *results, bool retain, const char *field,
    const char **param, RtxError *error)
{
    size_t expected = json_arr_size(calls);
    size_t actual = json_arr_size(results);
    if (actual != expected)
    {
        *param = field;
        if (expected)
            rtx_error(error, "This conversation expects %zu tool results in call order. The request contains %zu. Send an empty string for a deliberately empty result.", expected, actual);
        else
            rtx_error(error, "This conversation expects no tool results. The request contains %zu.", actual);
        return false;
    }
    for (size_t i = 0; i < actual; ++i)
    {
        json_val *id = json_obj_get(json_arr_get(calls, i), "id");
        json_val *result = json_arr_get(results, i);
        if (!json_is_str(result) || !rtx_tool_text_valid(json_get_str(result), json_get_len(result)))
        {
            *param = field;
            rtx_error(error, "results[%zu] must be a string without Gemma control markers.", i);
            return false;
        }
        if (!json_is_str(id))
            return native_invalid(param, "history", error, "A pending historical tool call has no call ID.");
        if (retain && !(result = json_val_mut_copy(doc, result)))
            return false;
        json_mut_val *message = native_message(doc, messages, "tool", result);
        if (!message || !json_mut_obj_add_val(doc, message, "tool_call_id", id))
            return false;
    }
    return true;
}

static bool native_history(json_mut_doc *doc, json_mut_val *messages, json_val *history, json_val **pending, size_t *anchor,
    RtxNativeImageSource *sources, size_t *source_count, const char **param, RtxError *error)
{
    static const char *const input_fields[] = {"images", "text", "results", "options"};
    static const char *const option_fields[] = {"max_tokens"};
    static const char *const text_fields[] = {"type", "text"};
    static const char *const reasoning_fields[] = {"type", "block", "text"};
    static const char *const call_fields[] = {"type", "name", "arguments"};
    json_mut_val *assistant = NULL;
    json_mut_val *parts = NULL;
    json_mut_val *calls = NULL;
    for (size_t i = 0; i < json_arr_size(history); ++i)
    {
        json_val *event = json_arr_get(history, i);
        json_val *type = json_obj_get(event, "type");
        json_val *text = json_obj_get(event, "text");
        if (!type)
        {
            json_val *images = json_obj_get(event, "images");
            json_val *results = json_obj_get(event, "results");
            json_val *options = json_obj_get(event, "options");
            bool new_user = text || json_arr_size(images);
            if (!native_fields(event, input_fields, 4) || (text && !json_is_str(text)) ||
                (images && !json_is_arr(images)) || (results && !json_is_arr(results)) ||
                (options && (!native_fields(options, option_fields, 1) || !native_limit(json_obj_get(options, "max_tokens")))))
            {
                *param = "history";
                rtx_error(error, "history[%zu] must be an input with distinct images, text and results fields, with optional options.max_tokens.", i);
                return false;
            }
            if (!native_results(doc, messages, calls, results, false, "history", param, error))
                return false;
            if (new_user)
            {
                if (!native_user(doc, messages, text, images, sources, source_count, param, error))
                    return false;
                *anchor = json_arr_size(messages);
            }
            else if (!json_arr_size(results))
            {
                *param = "history";
                rtx_error(error, "history[%zu] must provide text, images, or the expected tool results.", i);
                return false;
            }
            assistant = NULL;
            calls = NULL;
            continue;
        }
        bool is_text = json_equals_str(type, "text");
        bool reasoning = json_equals_str(type, "reasoning");
        bool call = json_equals_str(type, "call");
        json_val *name = json_obj_get(event, "name");
        json_val *arguments = json_obj_get(event, "arguments");
        if (!*anchor || (is_text && (!native_fields(event, text_fields, 2) || !json_is_str(text))) ||
            (reasoning && (!native_fields(event, reasoning_fields, 3) || !json_is_str(text) || !json_is_uint(json_obj_get(event, "block")))) ||
            (call && (!native_fields(event, call_fields, 3) || !rtx_tool_name_valid(json_get_str(name), json_get_len(name)) || !json_is_obj(arguments))) ||
            (!is_text && !reasoning && !call))
        {
            *param = "history";
            rtx_error(error, "history[%zu] must be a text, reasoning or call event following a user input.", i);
            return false;
        }
        if (!assistant)
        {
            parts = json_mut_arr(doc);
            assistant = native_assistant(doc, messages, parts);
            if (!assistant)
                return false;
        }
        if (call)
        {
            if (!calls)
            {
                calls = json_mut_arr(doc);
                if (!calls || !json_mut_obj_add_val(doc, assistant, "tool_calls", calls))
                    return false;
            }
            if (!native_call(doc, calls, name, arguments) || !json_mut_arr_append(parts, json_mut_arr(doc)))
                return false;
        }
        else if (!json_mut_arr_append(json_arr_get(parts, json_arr_size(parts) - 1), reasoning ? event : text))
            return false;
    }
    *pending = calls;
    return true;
}

static bool native_save_history(RtxNativeInput *input, json_val *messages, size_t first)
{
    json_mut_doc *doc = input->document;
    for (size_t i = first; i < json_arr_size(messages); ++i)
    {
        json_val *message = json_arr_get(messages, i);
        json_val *content = json_obj_get(message, "content");
        json_mut_val *stored = native_message(doc, input->history, json_get_str(json_obj_get(message, "role")), json_val_mut_copy(doc, content));
        json_val *id = json_obj_get(message, "tool_call_id");
        json_val *calls = json_obj_get(message, "tool_calls");
        json_val *parts = json_obj_get(message, "native_parts");
        if (!stored || (id && !json_mut_obj_add_val(doc, stored, "tool_call_id", id)) ||
            (calls && !json_mut_obj_add_val(doc, stored, "tool_calls", json_val_mut_copy(doc, calls))))
            return false;
        if (!parts)
            continue;
        json_mut_val *saved = json_mut_arr(doc);
        if (!saved || !json_mut_obj_add_val(doc, stored, "native_parts", saved))
            return false;
        for (size_t j = 0; j < json_arr_size(parts); ++j)
        {
            json_val *part = json_arr_get(parts, j);
            json_mut_val *visible = json_mut_arr(doc);
            if (!visible || !json_mut_arr_append(saved, visible))
                return false;
            for (size_t k = 0; k < json_arr_size(part); ++k)
            {
                json_val *piece = json_arr_get(part, k);
                if (json_is_str(piece) && !json_mut_arr_append(visible, json_val_mut_copy(doc, piece)))
                    return false;
            }
        }
    }
    return true;
}

static bool native_tokenize(RtxNativeInput *input, const char *prompt, size_t length, size_t skip, RtxByteSpan *spans, size_t span_count,
    RtxByteSpan *literal_spans, size_t literal_count, RtxChatImage *images, size_t image_count,
    const RtxNativeImageSource *sources, json_val *old_pins,
    size_t boundary_bytes, uint32_t *boundary_tokens, const char **param, RtxError *error)
{
    uint32_t image_tokens[RTX_IMAGE_MAX_COUNT], image_starts[RTX_IMAGE_MAX_COUNT];
    RtxTokenPins new_pins = {0};
    bool success = false;
    const uint32_t *ids = NULL;
    size_t prefix = input->resume ? rtx_checkpoint_tokens(input->resume, &ids) : 0;
    size_t retained = 0;
    for (size_t i = 0; i < span_count; ++i)
        if (spans[i].end > skip)
            spans[retained++] = (RtxByteSpan){spans[i].start > skip ? spans[i].start - skip : 0, spans[i].end - skip};
    for (size_t i = 0; i < literal_count; ++i)
    {
        if (literal_spans[i].start < skip)
            goto done;
        literal_spans[i].start -= skip;
        literal_spans[i].end -= skip;
    }
    if (image_count)
    {
        if (!input->prepare_images)
            goto done;
        for (size_t i = 0; i < image_count; ++i)
        {
            if (images[i].marker.start < skip)
                goto done;
            images[i].marker.start -= skip;
            images[i].marker.end -= skip;
        }
        input->image_data = calloc(image_count, sizeof(*input->image_data));
        input->images = calloc(image_count, sizeof(*input->images));
        if (!input->image_data || !input->images)
            goto done;
        input->options.image_count = image_count;
        if (!input->prepare_images(input->prepare_images_user, sources, image_count, input->image_data, error))
        {
            *param = "images";
            goto done;
        }
        for (size_t i = 0; i < image_count; ++i)
            image_tokens[i] = (uint32_t)input->image_data[i].token_count;
    }
    if (!rtx_chat_tokenize_native_prefix(input->tokenizer, prompt + skip, length - skip, spans, retained, literal_spans, literal_count,
            images, image_count, image_tokens, image_starts, &input->tokens, &new_pins,
            boundary_bytes, boundary_tokens, error))
    {
        *param = "text";
        goto done;
    }
    size_t count = prefix + input->tokens.count;
    if (!count || count > 262144)
    {
        *param = "text";
        rtx_error(error, "The prompt contains %zu tokens. The context holds at most 262144 tokens including output.", count);
        goto done;
    }
    size_t remaining = 262144 - count;
    size_t limit = input->options.max_tokens;
    if ((!limit && remaining < 16384) || limit > remaining)
    {
        *param = "options.max_tokens";
        if (limit)
            rtx_error(error, "options.max_tokens is %zu, but the prompt leaves only %zu context positions.", limit, remaining);
        else
            rtx_error(error, "The prompt leaves only %zu context positions. Set options.max_tokens explicitly to at least 64 and within the available context.", remaining);
        goto done;
    }
    input->options.max_tokens = limit ? limit : remaining < 65536 ? remaining : 65536;
    if (prefix)
    {
        uint32_t *full = realloc(input->tokens.ids, count * sizeof(*full));
        if (!full)
            goto done;
        memmove(full + prefix, full, input->tokens.count * sizeof(*full));
        memcpy(full, ids, prefix * sizeof(*full));
        input->tokens = (RtxTokens){full, count};
    }
    size_t saved_count = json_arr_size(old_pins);
    if (saved_count > 262144)
        goto done;
    if (saved_count || new_pins.count)
    {
        input->pins.indices = malloc((saved_count + new_pins.count) * sizeof(*input->pins.indices));
        if (!input->pins.indices)
            goto done;
        uint64_t previous = 0;
        for (size_t i = 0; i < saved_count; ++i)
        {
            json_val *pin = json_arr_get(old_pins, i);
            uint64_t index = json_get_uint(pin);
            if (!json_is_uint(pin) || index >= 262144 || (i && index <= previous))
            {
                rtx_error(error, "The checkpoint contains invalid assistant pin indices.");
                goto done;
            }
            if (index < prefix)
                input->pins.indices[input->pins.count++] = (uint32_t)index;
            previous = index;
        }
        for (size_t i = 0; i < new_pins.count; ++i)
            input->pins.indices[input->pins.count++] = (uint32_t)prefix + new_pins.indices[i];
    }
    if (input->retain_pins)
    {
        input->options.assistant_pins = input->pins.indices;
        input->options.assistant_pin_count = input->pins.count;
    }
    for (size_t i = 0; i < image_count; ++i)
        input->images[i] = (RtxGenerationImage){(uint32_t)prefix + image_starts[i], image_tokens[i], input->image_data + i};
    input->options.images = input->images;
    success = true;
done:
    rtx_token_pins_free(&new_pins);
    return success;
}

static bool native_prompt(RtxNativeInput *input, json_val *messages, json_val *old_pins,
    const RtxNativeImageSource *sources, size_t source_count, bool continuation, bool new_user, bool pending, bool first_turn,
    const char **param, RtxError *error)
{
    static const char clean_prefix[] = "<bos><|turn>system\n<|think|>\n<turn|>\n<|turn>";
    static const char raw_prefix[] = "<bos><|turn>model\n";
    static const char model_header[] = "<|turn>model\n";
    static const char response_marker[] = "<|tool_response>";
    static const char thought_open[] = "<|channel>thought\n";
    char *prompt = NULL;
    size_t length = 0;
    size_t skip = 0;
    size_t anchor = 0;
    RtxByteSpan *spans = NULL;
    RtxByteSpan *literal_spans = NULL;
    RtxChatImage *images = NULL;
    size_t span_count = 0;
    size_t literal_count = 0;
    size_t image_count = 0;
    size_t prefix_tokens = 0;
    size_t start_prefix_bytes = 0;
    bool success = false;
    bool clean_replay = continuation && new_user && input->reasoning;
    if (!rtx_chat_render_native(messages, continuation ? NULL : input->tools, input->reasoning, &prompt, &length,
            &spans, &span_count, &images, &image_count, &literal_spans, &literal_count, first_turn ? &start_prefix_bytes : NULL,
            input->capture_clean ? &anchor : NULL, error))
    {
        *param = continuation ? (new_user ? "text" : "results") : "history";
        goto done;
    }
    if (image_count != source_count)
        goto done;
    input->reasoning_open = input->reasoning && length >= sizeof(thought_open) - 1 &&
        !memcmp(prompt + length - (sizeof(thought_open) - 1), thought_open, sizeof(thought_open) - 1);
    if (continuation)
    {
        const uint32_t *ids = NULL;
        prefix_tokens = rtx_checkpoint_tokens(input->resume, &ids);
        if (!prefix_tokens || !ids)
            goto done;
        uint32_t last = ids[prefix_tokens - 1];
        if (clean_replay)
        {
            skip = sizeof(clean_prefix) - 1;
            if (length <= skip || memcmp(prompt, clean_prefix, skip))
                goto done;
        }
        else if (pending)
        {
            size_t marker_length = sizeof(response_marker) - 1;
            while (skip + marker_length <= length && memcmp(prompt + skip, response_marker, marker_length))
                ++skip;
            if (skip + marker_length > length || last != 50)
            {
                rtx_error(error, "The checkpoint does not end at the tool-response marker for its pending calls.");
                goto done;
            }
            skip += marker_length;
        }
        else
        {
            skip = sizeof(raw_prefix) - 1;
            if (length <= skip || memcmp(prompt, raw_prefix, skip) || strncmp(prompt + skip, "<turn|>\n", 8))
                goto done;
            if (last == 106)
                skip += 7;
        }
    }
    if (input->capture_clean && (anchor <= skip || length - anchor < sizeof(model_header) - 1 ||
            memcmp(prompt + anchor, model_header, sizeof(model_header) - 1)))
        goto done;
    uint32_t boundary_tokens = 0;
    size_t boundary_bytes = start_prefix_bytes ? start_prefix_bytes : anchor ? anchor - skip : 0;
    if (!native_tokenize(input, prompt, length, skip, spans, span_count, literal_spans, literal_count, images, image_count, sources, old_pins,
            boundary_bytes, &boundary_tokens, param, error))
        goto done;
    if (start_prefix_bytes)
        input->start_prefix_tokens = boundary_tokens;
    if (input->capture_clean)
    {
        size_t capture_tokens = boundary_tokens ? prefix_tokens + boundary_tokens + 1 : 0;
        if (start_prefix_bytes)
        {
            /* The single user turn ends at the final model header. The tokenizer tracked the system prefix. */
            capture_tokens = input->tokens.count;
            while (capture_tokens && input->tokens.ids[capture_tokens - 1] != 105)
                --capture_tokens;
        }
        if (!capture_tokens || capture_tokens >= input->tokens.count || input->tokens.ids[capture_tokens - 1] != 105)
            goto done;
        input->options.capture_prompt_tokens = (uint32_t)capture_tokens;
    }
    success = true;
done:
    free(images);
    free(spans);
    free(literal_spans);
    free(prompt);
    if (!success && !error->message[0])
        rtx_error(error, "Could not prepare a consistent native conversation prompt.");
    return success;
}

bool rtx_native_input_prepare(RtxNativeInput *input, json_val *root, bool continuation, const RtxTokenizer *tokenizer,
    RtxCheckpoint *raw, RtxCheckpoint *clean, const char *metadata, bool assistant_pins, const char **param, RtxError *error)
{
    static const char *const fields[] = {"results", "images", "text", "options", "system", "tools", "history"};
    *param = NULL;
    if (!native_fields(root, fields, continuation ? 4 : 7))
        return native_invalid(param, "request", error, continuation ?
            "A continuation accepts only distinct results, images, text and options fields." :
            "A start accepts only distinct system, tools, history, results, images, text and options fields.");
    if (!native_options(input, root, continuation, param, error))
        return false;
    json_val *text = json_obj_get(root, "text");
    json_val *images = json_obj_get(root, "images");
    json_val *results = json_obj_get(root, "results");
    json_val *system = json_obj_get(root, "system");
    json_val *history = json_obj_get(root, "history");
    if (text && !json_is_str(text))
        return native_invalid(param, "text", error, "text must be a string.");
    if (images && !json_is_arr(images))
        return native_invalid(param, "images", error, "images must be an array of images.");
    if (results && !json_is_arr(results))
        return native_invalid(param, "results", error, "results must be an array of result strings in call order.");
    if (system && !json_is_str(system))
        return native_invalid(param, "system", error, "system must be a string.");
    if (history && !json_is_arr(history))
        return native_invalid(param, "history", error, "history must be an array of client inputs and model events.");
    bool new_user = text || json_arr_size(images);
    RtxNativeImageSource sources[RTX_IMAGE_MAX_COUNT];
    size_t source_count = 0;
    json_val *old_pins = NULL;
    input->tokenizer = tokenizer;
    input->retain_pins = assistant_pins;
    input->document = json_mut_doc_new(NULL);
    if (!input->document)
        goto failed;
    input->history = json_mut_arr(input->document);
    json_mut_val *messages = json_mut_arr(input->document);
    if (!input->history || !messages)
        goto failed;
    if (continuation)
    {
        input->loaded = metadata ? json_read(metadata, strlen(metadata), JSON_READ_BIGNUM_AS_RAW) : NULL;
        json_val *state = json_doc_get_root(input->loaded);
        json_val *reasoning = json_obj_get(state, "reasoning");
        input->tools = json_obj_get(state, "tools");
        history = json_obj_get(state, "history");
        old_pins = json_obj_get(state, "pins");
        if (!json_is_bool(reasoning) || !json_is_arr(input->tools) || !json_is_arr(history) || !json_is_arr(old_pins))
        {
            rtx_error(error, "The checkpoint contains invalid conversation metadata.");
            return false;
        }
        input->reasoning = json_get_bool(reasoning);
        input->resume = input->reasoning && new_user ? clean : raw;
        input->options.resume = input->resume;
    }
    else if (!native_definitions(input, json_obj_get(root, "tools"), param, error))
        goto failed;

    size_t count = json_arr_size(history);
    json_val *calls = NULL;
    size_t anchor_message = 0;
    if (!continuation)
    {
        if ((system && !native_message(input->document, messages, "system", system)) ||
            !native_history(input->document, messages, history, &calls, &anchor_message, sources, &source_count, param, error))
            goto failed;
    }
    else
    {
        json_val *previous = count ? json_arr_get(history, count - 1) : NULL;
        if (json_equals_str(json_obj_get(previous, "role"), "assistant"))
            calls = json_obj_get(previous, "tool_calls");
        if (new_user && input->reasoning)
        {
            if (!native_append(messages, history, 0))
                goto failed;
        }
        else if (json_arr_size(calls) || new_user)
        {
            json_mut_val *assistant = native_message(input->document, messages, "assistant", json_mut_null(input->document));
            if (!assistant || (json_arr_size(calls) && !json_mut_obj_add_val(input->document, assistant, "tool_calls", calls)))
                goto failed;
        }
    }

    bool pending = json_arr_size(calls) != 0;
    if (!native_results(input->document, messages, calls, results, continuation && !new_user, "results", param, error))
        goto failed;
    if (!new_user && !pending)
        return native_invalid(param, "request", error, "Provide a new user text, at least one image, or the expected tool results.");
    if (continuation && !input->resume)
    {
        rtx_error(error, "The checkpoint is missing the requested conversation state.");
        return false;
    }
    if (new_user)
    {
        if (!native_user(input->document, messages, text, images, sources, &source_count, param, error))
            goto failed;
    }
    else if (continuation)
    {
        if (!native_append(input->history, history, 0) || !native_append(input->history, messages, 1))
            goto failed;
    }
    else if (!native_save_history(input, messages, anchor_message))
        goto failed;

    input->capture_clean = input->reasoning && (!continuation || new_user);
    return native_prompt(input, messages, old_pins, sources, source_count, continuation, new_user, pending,
        !continuation && !count, param, error);
failed:
    if (!error->message[0])
        rtx_error(error, "Could not allocate native conversation input.");
    return false;
}

static bool native_generated_pins(const RtxNativeInput *input, json_mut_doc *doc, json_mut_val *pins, const RtxCheckpoint *raw,
    size_t expected, RtxError *error)
{
    const uint32_t *ids = NULL;
    size_t count = raw ? rtx_checkpoint_tokens(raw, &ids) : 0;
    if (!ids || count <= input->tokens.count || ids[count - 1] != 50)
    {
        rtx_error(error, "Generated tool calls did not end at the tool-response marker. No checkpoint was published.");
        return false;
    }
    size_t start = SIZE_MAX;
    size_t completed = 0;
    for (size_t i = input->tokens.count; i < count; ++i)
    {
        if (ids[i] == 48 && start == SIZE_MAX)
            start = i;
        else if (ids[i] == 49 && start != SIZE_MAX)
        {
            for (size_t k = start; k <= i; ++k)
                if (!json_mut_arr_add_uint(doc, pins, k))
                    return false;
            start = SIZE_MAX;
            ++completed;
        }
    }
    if (completed != expected || start != SIZE_MAX)
    {
        rtx_error(error, "Generated tool-call markers do not match the exposed calls. No checkpoint was published.");
        return false;
    }
    return json_mut_arr_add_uint(doc, pins, count - 1);
}

bool rtx_native_input_finish(const RtxNativeInput *input, const json_val *visible_events, const RtxCheckpoint *raw, char **metadata, RtxError *error)
{
    *metadata = NULL;
    json_mut_doc *doc = json_mut_doc_new(NULL);
    json_mut_val *state = json_mut_obj(doc);
    json_mut_val *history = json_mut_arr(doc);
    json_mut_val *pins = json_mut_arr_with_uint32(doc, input->pins.indices, input->pins.count);
    if (!state || !history || !pins || !json_mut_obj_add_bool(doc, state, "reasoning", input->reasoning) ||
        !json_mut_obj_add_val(doc, state, "tools", input->tools) || !json_mut_obj_add_val(doc, state, "history", history) ||
        !json_mut_obj_add_val(doc, state, "pins", pins))
        goto done;
    for (size_t i = 0; i < json_arr_size(input->history); ++i)
    {
        json_val *message = json_arr_get(input->history, i);
        json_val *role = json_obj_get(message, "role");
        json_val *body = json_obj_get(message, "content");
        json_mut_val *visible = native_message(doc, history, json_get_str(role), body ? body : json_mut_null(doc));
        json_val *tool_calls = json_obj_get(message, "tool_calls");
        json_val *id = json_obj_get(message, "tool_call_id");
        json_val *parts = json_obj_get(message, "native_parts");
        if (!visible || (tool_calls && !json_mut_obj_add_val(doc, visible, "tool_calls", tool_calls)) ||
            (id && !json_mut_obj_add_val(doc, visible, "tool_call_id", id)) ||
            (parts && !json_mut_obj_add_val(doc, visible, "native_parts", parts)))
            goto done;
    }
    if (input->reasoning)
    {
        json_mut_val *parts = json_mut_arr(doc);
        json_mut_val *message = native_assistant(doc, history, parts);
        json_mut_val *part = json_arr_get(parts, 0);
        json_mut_val *calls = json_mut_arr(doc);
        if (!message || !calls)
            goto done;
        for (size_t i = 0; i < json_arr_size(visible_events); ++i)
        {
            json_val *event = json_arr_get(visible_events, i);
            json_val *text = json_obj_get(event, "text");
            if (text)
            {
                if (!json_is_str(text) || !json_mut_arr_append(part, text))
                    goto done;
                continue;
            }
            json_val *name = json_obj_get(event, "name");
            json_val *arguments = json_obj_get(event, "arguments");
            if (!rtx_tool_name_valid(json_get_str(name), json_get_len(name)) || !json_is_obj(arguments))
                goto done;
            part = json_mut_arr(doc);
            if (!native_call(doc, calls, name, arguments) || !json_mut_arr_append(parts, part))
                goto done;
        }
        size_t count = json_arr_size(calls);
        if (count && (!json_mut_obj_add_val(doc, message, "tool_calls", calls) || !native_generated_pins(input, doc, pins, raw, count, error)))
            goto done;
    }
    size_t length;
    *metadata = json_mut_val_write(state, 0, &length);
    if (*metadata && length > 128 * 1024 * 1024)
    {
        free(*metadata);
        *metadata = NULL;
    }
done:
    json_mut_doc_free(doc);
    if (!*metadata && !error->message[0])
        rtx_error(error, "Could not store the native conversation metadata.");
    return *metadata != NULL;
}

void rtx_native_input_free(RtxNativeInput *input)
{
    for (size_t i = 0; i < input->options.image_count; ++i)
        rtx_image_free(input->image_data + i);
    free(input->image_data);
    free(input->images);
    rtx_tokens_free(&input->tokens);
    rtx_token_pins_free(&input->pins);
    json_doc_free(input->loaded);
    json_mut_doc_free(input->document);
    *input = (RtxNativeInput){0};
}
