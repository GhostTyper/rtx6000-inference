#include "assistant.h"
#include "engine_internal.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct RtxAssistant
{
    RtxEngine *engine;
    Layer layers[4];
    Matrix pre, post, head;
    CUdeviceptr final_norm;
    CUdeviceptr combined, h, norm, q, attention, output, gate, up, raw, logits;
    CUdeviceptr position, next_id, partials, stats, greedy_partials, results;
    CUdeviceptr new_k[2], new_v[2], new_ks[2], new_vs[2];
    CUfunction add_op, gate_op, scale_op, rope_op, cast_op, round_op, argmax_op;
    CUmodule fp8_module;
    CUfunction fp8_scale_op, fp8_logits_scale_op;
    CUdeviceptr fp8_input, fp8_scales;
};

static bool load_matrix(RtxAssistant *assistant, const RtxModel *model, const char *name,
    int input, int output, Matrix *matrix, RtxError *error)
{
    const RtxTensor *value = rtx_gpu_tensor(model, name, RTX_DTYPE_BF16, (size_t)output, (size_t)input, error);
    if (value == NULL)
        return false;
    CUdeviceptr source = 0;
    uint32_t rows = (uint32_t)output;
    uint32_t width = (uint32_t)input;
    void *quantize[] = {&matrix->weight, &matrix->scales, &source, &rows, &rows, &width};
    bool success = rtx_gpu_allocate(assistant->engine, &matrix->weight, (size_t)output * input, error) &&
        rtx_gpu_allocate(assistant->engine, &matrix->scales, (size_t)output * sizeof(float), error) &&
        rtx_gpu_ok(cuMemAlloc(&source, value->size), error, "allocate temporary assistant BF16 weights") &&
        rtx_gpu_ok(cuMemcpyHtoD(source, value->data, value->size), error, "upload assistant BF16 weights") &&
        rtx_gpu_ok(cuStreamSynchronize(NULL), error, "assistant BF16 upload fence") &&
        rtx_gpu_launch(&assistant->engine->execution, assistant->engine->padded_quant_op, rows, 1, 1, 256, quantize, error);
    if (source != 0)
    {
        bool complete = rtx_gpu_ok(cuStreamSynchronize(assistant->engine->execution.stream), error, "quantize assistant weights");
        bool freed = rtx_gpu_ok(cuMemFree(source), error, "release temporary assistant BF16 weights");
        success = success && complete && freed;
    }
    if (!success)
        return false;
    matrix->input = input;
    matrix->output = output;
    return true;
}

static bool load_layer(RtxAssistant *assistant, const RtxModel *model, int index, RtxError *error)
{
    Layer *layer = &assistant->layers[index];
    const Layer *target = &assistant->engine->layers[index == 3 ? 59 : 58];
    layer->heads = target->heads;
    layer->dim = target->dim;
    const char *suffixes[] = {"self_attn.q_proj.weight", "self_attn.o_proj.weight", "mlp.gate_proj.weight",
        "mlp.up_proj.weight", "mlp.down_proj.weight"};
    Matrix *matrices[] = {&layer->q, &layer->o, &layer->gate, &layer->up, &layer->down};
    int inputs[] = {1024, (int)(32 * layer->dim), 1024, 1024, 8192};
    int outputs[] = {(int)(32 * layer->dim), 1024, 8192, 8192, 1024};
    char name[192];
    for (size_t i = 0; i < sizeof(matrices) / sizeof(matrices[0]); i++)
    {
        snprintf(name, sizeof(name), "model.layers.%d.%s", index, suffixes[i]);
        if (!load_matrix(assistant, model, name, inputs[i], outputs[i], matrices[i], error))
            return false;
    }
    const char *vectors[] = {"input_layernorm.weight", "post_attention_layernorm.weight", "pre_feedforward_layernorm.weight",
        "post_feedforward_layernorm.weight", "self_attn.q_norm.weight", "layer_scalar"};
    CUdeviceptr *destinations[] = {&layer->input_norm, &layer->post_attention_norm, &layer->pre_ffn_norm,
        &layer->post_ffn_norm, &layer->q_norm, &layer->scalar};
    size_t widths[] = {1024, 1024, 1024, 1024, layer->dim, 1};
    for (size_t i = 0; i < sizeof(vectors) / sizeof(vectors[0]); i++)
    {
        snprintf(name, sizeof(name), "model.layers.%d.%s", index, vectors[i]);
        if (!rtx_gpu_load_vector(assistant->engine, model, name, widths[i], destinations[i], error))
            return false;
    }
    return true;
}

static bool fp8_matmul(RtxAssistant *assistant, const Matrix *matrix,
    CUdeviceptr input, CUdeviceptr raw, uint32_t rows, RtxError *error)
{
    uint32_t gemm_rows = (rows + 7) / 8 * 8;
    uint32_t width = (uint32_t)matrix->input;
    void *quantize[] = {&assistant->fp8_input, &assistant->fp8_scales, &input, &rows, &gemm_rows, &width};
    unsigned threads = rows <= 32 && width >= 8192 ? 1024 : 256;
    return rtx_gpu_launch(&assistant->engine->execution, assistant->engine->padded_quant_op,
            gemm_rows, 1, 1, threads, quantize, error) &&
        rtx_gpu_matmul(&assistant->engine->execution, matrix->weight, assistant->fp8_input, raw,
            matrix->input, matrix->output, (int)gemm_rows, CUDA_R_8F_E4M3, error);
}

static bool fp8_linear(RtxAssistant *assistant, const Matrix *matrix, CUdeviceptr input,
    CUdeviceptr output, CUdeviceptr raw, uint32_t rows, bool logits, RtxError *error)
{
    uint32_t width = (uint32_t)matrix->output;
    uint32_t count = rows * width;
    CUdeviceptr weight_scales = matrix->scales;
    void *scale[] = {&output, &raw, &assistant->fp8_scales, &weight_scales, &rows, &width};
    return fp8_matmul(assistant, matrix, input, raw, rows, error) &&
        rtx_gpu_launch(&assistant->engine->execution, logits ? assistant->fp8_logits_scale_op : assistant->fp8_scale_op,
            (count + 255) / 256, 1, 1, 256, scale, error);
}

static bool assistant_head(RtxAssistant *assistant, CUdeviceptr input,
    CUdeviceptr output, CUdeviceptr raw, uint32_t rows, RtxError *error)
{
    return fp8_linear(assistant, &assistant->head, input, output, raw, rows, true, error);
}

static bool prepare_plans(RtxAssistant *assistant, RtxError *error)
{
    RtxEngine *engine = assistant->engine;
    const Matrix *matrices[23] = {&assistant->pre, &assistant->post, &assistant->head};
    unsigned count = 3;
    for (unsigned i = 0; i < 4; i++)
    {
        const Layer *layer = &assistant->layers[i];
        matrices[count++] = &layer->q;
        matrices[count++] = &layer->o;
        matrices[count++] = &layer->gate;
        matrices[count++] = &layer->up;
        matrices[count++] = &layer->down;
    }
    for (unsigned i = 0; i < count; i++)
        if (rtx_gpu_gemm_plan(&engine->execution, matrices[i]->input, matrices[i]->output, 8, CUDA_R_8F_E4M3, error) == NULL)
            return false;
    if (!rtx_gpu_ok(cuStreamSynchronize(NULL), error, "assistant weight upload fence") ||
        !rtx_gpu_ok(cuMemsetD8Async(assistant->q, 0, 16384 * 2, engine->execution.stream), error, "initialize assistant warmup input"))
        return false;
    for (unsigned i = 0; i < count; i++)
    {
        if (!fp8_matmul(assistant, matrices[i], assistant->q, assistant->raw, 1, error))
            return false;
    }
    return rtx_gpu_ok(cuStreamSynchronize(engine->execution.stream), error, "prepare assistant GEMMs");
}

RtxAssistant *rtx_assistant_open(RtxEngine *engine, const char *directory, const char *kernel_directory, CUmodule helpers, RtxError *error)
{
    if (engine == NULL || directory == NULL || helpers == NULL)
    {
        rtx_error(error, "Invalid assistant construction arguments");
        return NULL;
    }
    const Layer *local = &engine->layers[58];
    const Layer *global = &engine->layers[59];
    if (local->dim != 256 || local->heads != 16 || local->window != 1024 || local->capacity < 1024 ||
        global->dim != 512 || global->heads != 4 || global->window != 0 || global->capacity == 0)
    {
        rtx_error(error, "Assistant requires target layer58 local and layer59 global KV geometry");
        return NULL;
    }
    RtxAssistant *assistant = calloc(1, sizeof(*assistant));
    if (assistant == NULL)
    {
        rtx_error(error, "Cannot allocate assistant state");
        return NULL;
    }
    assistant->engine = engine;
    RtxModel *model = rtx_model_open_assistant(directory, error);
    if (model == NULL)
        goto fail;
    char path[4096];
    if (kernel_directory == NULL ||
        snprintf(path, sizeof(path), "%s/precision_assistant.cubin", kernel_directory) >= (int)sizeof(path) ||
        !rtx_gpu_ok(cuModuleLoad(&assistant->fp8_module, path), error, "load precision_assistant.cubin") ||
        !rtx_gpu_ok(cuModuleGetFunction(&assistant->fp8_logits_scale_op, assistant->fp8_module,
            "assistant_fp8_scale_f32"), error, "assistant_fp8_scale_f32") ||
        !rtx_gpu_ok(cuModuleGetFunction(&assistant->fp8_scale_op, engine->ops_module, "linear_scale"), error, "linear_scale"))
        goto fail;
    if (!load_matrix(assistant, model, "pre_projection.weight", 10752, 1024, &assistant->pre, error) ||
        !load_matrix(assistant, model, "post_projection.weight", 1024, 5376, &assistant->post, error) ||
        !load_matrix(assistant, model, "model.embed_tokens.weight", 1024, 262144, &assistant->head, error) ||
        !rtx_gpu_load_vector(engine, model, "model.norm.weight", 1024, &assistant->final_norm, error))
        goto fail;
    for (unsigned i = 0; i < 4; i++)
        if (!load_layer(assistant, model, (int)i, error))
            goto fail;
    const char *names[] = {"add", "gate", "layer_scale", "rope"};
    CUfunction *functions[] = {&assistant->add_op, &assistant->gate_op, &assistant->scale_op, &assistant->rope_op};
    for (unsigned i = 0; i < 4; i++)
        if (!rtx_gpu_ok(cuModuleGetFunction(functions[i], engine->ops_module, names[i]), error, names[i]))
            goto fail;
    if (!rtx_gpu_ok(cuModuleGetFunction(&assistant->cast_op, helpers, "mtp_cast_bf16"), error, "mtp_cast_bf16") ||
        !rtx_gpu_ok(cuModuleGetFunction(&assistant->round_op, helpers, "mtp_round_bf16"), error, "mtp_round_bf16") ||
        !rtx_gpu_ok(cuModuleGetFunction(&assistant->argmax_op, helpers, "mtp_argmax_partial_bf16"), error, "mtp_argmax_partial_bf16"))
        goto fail;
    if (!rtx_gpu_allocate(engine, &assistant->q, 16384 * 2, error) ||
        !rtx_gpu_allocate(engine, &assistant->raw, 8 * 262144 * sizeof(float), error) ||
        !rtx_gpu_allocate(engine, &assistant->fp8_input, 64 * 16384, error) ||
        !rtx_gpu_allocate(engine, &assistant->fp8_scales, 64 * sizeof(float), error) ||
        !prepare_plans(assistant, error))
        goto fail;
    rtx_model_close(model);
    model = NULL;
    if (!rtx_gpu_ok(cuStreamSynchronize(engine->execution.stream), error, "prepare assistant graphs"))
        goto fail;
    return assistant;
fail:
    rtx_model_close(model);
    rtx_assistant_close(assistant);
    return NULL;
}

void rtx_assistant_close(RtxAssistant *assistant)
{
    if (assistant == NULL)
        return;
    if (assistant->engine->execution.stream != NULL)
        cuStreamSynchronize(assistant->engine->execution.stream);
    if (assistant->fp8_module != NULL)
        cuModuleUnload(assistant->fp8_module);
    free(assistant);
}

struct RtxAssistantBatch
{
    /* Borrow immutable weight/function descriptors; every activation used below
     * has its own allocation. Never close this view as an owning assistant. */
    RtxAssistant state;
    Layer caches[8][2];
    CUdeviceptr ids, feedback;
    uint32_t max_slots, slot_count;
    CUgraph graphs[4];
    CUgraphExec executables[4];
    uint8_t graph_retry_rounds[8][4];
    uint32_t window;
    CUmodule retained_attention_module;
    CUfunction retained_attention;
    CUdeviceptr retained[8];
    uint32_t retained_capacity[8];
    uint32_t *host_retained[8];
    CUevent retained_uploaded;
    bool retained_pending;
};

static bool batch_linear(RtxAssistantBatch *batch, const Matrix *matrix,
    CUdeviceptr input, CUdeviceptr output, uint32_t rows, RtxError *error)
{
    RtxAssistant *state = &batch->state;
    return fp8_linear(state, matrix, input, output, state->raw, rows, false, error);
}

static bool batch_attention(RtxAssistantBatch *batch, uint32_t type, RtxError *error)
{
    RtxAssistant *state = &batch->state;
    RtxEngine *engine = state->engine;
    uint32_t rows = 1, heads = 32, splits = type == 0 ? 32 : 128;
    for (uint32_t slot = 0; slot < batch->slot_count; slot++)
    {
        Layer *layer = &batch->caches[slot][type];
        CUdeviceptr position = state->position + slot * 4;
        CUdeviceptr q = state->q + (CUdeviceptr)slot * heads * layer->dim * 2;
        CUdeviceptr output = state->attention + (CUdeviceptr)slot * heads * layer->dim * 2;
        CUdeviceptr k = state->new_k[type] + (CUdeviceptr)slot * layer->heads * layer->dim;
        CUdeviceptr v = state->new_v[type] + (CUdeviceptr)slot * layer->heads * layer->dim;
        CUdeviceptr ks = state->new_ks[type] + (CUdeviceptr)slot * layer->heads * 4;
        CUdeviceptr vs = state->new_vs[type] + (CUdeviceptr)slot * layer->heads * 4;
        void *rope[] = {&q, &rows, &heads, &layer->dim, &position, &type};
        CUdeviceptr retained_count = batch->retained[slot];
        CUdeviceptr retained_keys = retained_count != 0 ? retained_count + sizeof(uint32_t) : 0;
        void *arguments[] = {&state->partials, &state->stats, &q,
            &layer->cache_k, &layer->cache_v, &layer->cache_ks, &layer->cache_vs,
            &k, &v, &ks, &vs, &rows, &heads, &layer->heads, &layer->dim,
            &position, &layer->capacity, &layer->window, &splits, &retained_keys, &retained_count};
        void *merge[] = {&output, &state->partials, &state->stats, &rows, &heads, &layer->dim, &splits};
        unsigned threads = type == 0 ? 64 : 512;
        unsigned shared = type == 0 ? 64 * layer->dim + 128 : 81920;
        CUfunction function = type == 0 ? engine->grouped_attention_op :
            batch->window != 0 ? batch->retained_attention : engine->tc_attention_op;
        if (!rtx_gpu_launch(&engine->execution, state->rope_op, heads, rows, 1, 256, rope, error) ||
            !rtx_gpu_ok(cuLaunchKernel(function, splits, layer->heads, 1, threads, 1, 1, shared,
                engine->execution.stream, arguments, NULL), error, "batch assistant target attention") ||
            !rtx_gpu_launch(&engine->execution, engine->merge_op, heads, rows, 1, 32, merge, error))
            return false;
    }
    return true;
}

static bool batch_forward(RtxAssistantBatch *batch, bool feedback, RtxError *error)
{
    RtxAssistant *state = &batch->state;
    RtxEngine *engine = state->engine;
    uint32_t rows = batch->slot_count, hidden = 1024;
    if (!batch_linear(batch, &state->pre, state->combined, state->h, rows, error))
        return false;
    for (uint32_t index = 0; index < 4; index++)
    {
        Layer *layer = &state->layers[index];
        uint32_t count = rows * hidden, gate_count = rows * 8192;
        void *residual[] = {&state->h, &state->h, &state->output, &count};
        void *gate[] = {&state->gate, &state->gate, &state->up, &gate_count};
        void *scale[] = {&state->h, &layer->scalar, &count};
        if (!rtx_gpu_norm(engine, &engine->execution, state->norm, state->h, layer->input_norm, rows, hidden, error) ||
            !batch_linear(batch, &layer->q, state->norm, state->q, rows, error) ||
            !rtx_gpu_norm(engine, &engine->execution, state->q, state->q, layer->q_norm, rows * 32, layer->dim, error) ||
            !batch_attention(batch, index == 3, error) ||
            !batch_linear(batch, &layer->o, state->attention, state->output, rows, error) ||
            !rtx_gpu_norm(engine, &engine->execution, state->output, state->output, layer->post_attention_norm, rows, hidden, error) ||
            !rtx_gpu_launch(&engine->execution, state->add_op, (count + 255) / 256, 1, 1, 256, residual, error) ||
            !rtx_gpu_norm(engine, &engine->execution, state->norm, state->h, layer->pre_ffn_norm, rows, hidden, error) ||
            !batch_linear(batch, &layer->gate, state->norm, state->gate, rows, error) ||
            !batch_linear(batch, &layer->up, state->norm, state->up, rows, error) ||
            !rtx_gpu_launch(&engine->execution, state->gate_op, (gate_count + 255) / 256, 1, 1, 256, gate, error) ||
            !batch_linear(batch, &layer->down, state->gate, state->output, rows, error) ||
            !rtx_gpu_norm(engine, &engine->execution, state->output, state->output, layer->post_ffn_norm, rows, hidden, error) ||
            !rtx_gpu_launch(&engine->execution, state->add_op, (count + 255) / 256, 1, 1, 256, residual, error) ||
            !rtx_gpu_launch(&engine->execution, state->scale_op, (count + 255) / 256, 1, 1, 256, scale, error))
            return false;
    }
    if (!rtx_gpu_norm(engine, &engine->execution, state->norm, state->h, state->final_norm, rows, hidden, error) ||
        (feedback && !batch_linear(batch, &state->post, state->norm, batch->feedback, rows, error)) ||
        !assistant_head(state, state->norm, state->logits, state->raw, rows, error))
        return false;
    return true;
}

static bool batch_run(RtxAssistantBatch *batch, uint32_t drafts, RtxError *error)
{
    RtxAssistant *state = &batch->state;
    RtxEngine *engine = state->engine;
    uint32_t rows = batch->slot_count;
    for (uint32_t draft = 0; draft < drafts; draft++)
    {
        for (uint32_t slot = 0; slot < rows; slot++)
        {
            uint32_t one = 1, width = 5376;
            CUdeviceptr combined = state->combined + (CUdeviceptr)slot * 10752 * 2;
            CUdeviceptr id = state->next_id + slot * 4;
            void *embedding[] = {&combined, &id, &engine->embedding, &one, &width};
            if (!rtx_gpu_launch(&engine->execution, engine->embedding_op, 1, 1, 1, 256, embedding, error))
                return false;
        }
        if (!batch_forward(batch, draft + 1 < drafts, error))
            return false;
        for (uint32_t slot = 0; slot < rows; slot++)
        {
            uint32_t vocabulary = 262144, partial_count = 256, advance = 0;
            CUdeviceptr logits = state->logits + (CUdeviceptr)slot * vocabulary * 4;
            CUdeviceptr result = state->results + ((CUdeviceptr)slot * 4 + draft) * sizeof(GreedyResult);
            CUdeviceptr next = state->next_id + slot * 4, position = state->position + slot * 4;
            void *partial[] = {&state->greedy_partials, &logits, &vocabulary};
            void *finish[] = {&result, &next, &position, &state->greedy_partials, &partial_count, &advance};
            if (!rtx_gpu_launch(&engine->execution, state->argmax_op, partial_count, 1, 1, 256, partial, error) ||
                !rtx_gpu_launch(&engine->execution, engine->argmax_finish_op, 1, 1, 1, 256, finish, error) ||
                !rtx_gpu_ok(cuMemcpyDtoDAsync(batch->ids + (slot * 5 + draft + 1) * 4, next, 4, engine->execution.stream),
                    error, "batch assistant save draft ID"))
                return false;
            if (draft + 1 < drafts &&
                !rtx_gpu_ok(cuMemcpyDtoDAsync(state->combined + ((CUdeviceptr)slot * 10752 + 5376) * 2,
                    batch->feedback + (CUdeviceptr)slot * 5376 * 2, 5376 * 2, engine->execution.stream),
                    error, "batch assistant recurrent feedback"))
                return false;
        }
    }
    return true;
}

static bool batch_capture(RtxAssistantBatch *batch, uint32_t drafts, uint8_t *retry_rounds, RtxError *error)
{
    RtxEngine *engine = batch->state.engine;
    CUgraph graph = NULL;
    CUgraphExec executable = NULL;
    if (!rtx_gpu_ok(cuStreamBeginCapture(engine->execution.stream, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL), error, "begin batch assistant capture"))
        return false;
    bool success = batch_run(batch, drafts, error);
    CUresult ended = cuStreamEndCapture(engine->execution.stream, &graph);
    if (!success || !rtx_gpu_ok(ended, error, "end batch assistant capture"))
    {
        if (graph != NULL) cuGraphDestroy(graph);
        return false;
    }
    const char *operation = "instantiate batch assistant graph";
    CUresult status = cuGraphInstantiateWithFlags(&executable, graph, 0);
    if (status == CUDA_SUCCESS)
    {
        operation = "upload batch assistant graph";
        status = cuGraphUpload(executable, engine->execution.stream);
    }
    if (status == CUDA_SUCCESS)
    {
        batch->graphs[drafts - 1] = graph;
        batch->executables[drafts - 1] = executable;
        return true;
    }
    bool recover = false;
    if (status == CUDA_ERROR_OUT_OF_MEMORY)
        recover = rtx_gpu_ok(cuStreamSynchronize(engine->execution.stream), error, "drain batch assistant after graph OOM");
    else
        rtx_gpu_ok(status, error, operation);
    if (executable != NULL) cuGraphExecDestroy(executable);
    cuGraphDestroy(graph);
    /* No graph has been launched. The caller can submit the same proposals
     * eagerly and let this shape try a graph again after memory pressure eases. */
    if (recover) *retry_rounds = 32;
    return recover;
}

static void batch_destroy_graphs(RtxAssistantBatch *batch)
{
    for (uint32_t i = 0; i < 4; i++)
    {
        if (batch->executables[i] != NULL) cuGraphExecDestroy(batch->executables[i]);
        if (batch->graphs[i] != NULL) cuGraphDestroy(batch->graphs[i]);
        batch->executables[i] = NULL;
        batch->graphs[i] = NULL;
    }
}

RtxAssistantBatch *rtx_assistant_batch_open(RtxAssistant *shared, uint32_t max_slots, uint32_t window, RtxError *error)
{
    if (shared == NULL || max_slots == 0 || max_slots > 8 || (window != 0 && window != 8192))
    {
        rtx_error(error, "Batch assistant requires shared weights and1..8 slots");
        return NULL;
    }
    RtxAssistantBatch *batch = calloc(1, sizeof(*batch));
    if (batch == NULL)
    {
        rtx_error(error, "Cannot allocate batch assistant state");
        return NULL;
    }
    batch->state = *shared;
    batch->max_slots = max_slots;
    batch->window = window;
    RtxAssistant *state = &batch->state;
    RtxEngine *engine = state->engine;
    uint32_t padded = 8;
    if (window != 0)
    {
        char path[4096];
        if (snprintf(path, sizeof(path), "%s/batch_tree.cubin", engine->kernel_directory) >= (int)sizeof(path) ||
            !rtx_gpu_ok(cuModuleLoad(&batch->retained_attention_module, path), error, "load batch_tree.cubin"))
            goto fail;
        const char *global = "tree_attention_global_fixed2211";
        if (!rtx_gpu_ok(cuModuleGetFunction(&batch->retained_attention, batch->retained_attention_module, global), error, global) ||
            !rtx_gpu_ok(cuFuncSetAttribute(batch->retained_attention, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 81920),
                error, "batch tree global shared memory"))
            goto fail;
    }
    if (window != 0 && !rtx_gpu_ok(cuEventCreate(&batch->retained_uploaded, CU_EVENT_DISABLE_TIMING), error, "create retention upload fence"))
        goto fail;
    struct {CUdeviceptr *pointer; size_t bytes;} buffers[] = {
        {&state->combined, (size_t)max_slots * 10752 * 2}, {&state->h, (size_t)max_slots * 1024 * 2},
        {&state->norm, (size_t)max_slots * 1024 * 2}, {&state->q, (size_t)max_slots * 16384 * 2},
        {&state->attention, (size_t)max_slots * 16384 * 2}, {&state->output, (size_t)max_slots * 1024 * 2},
        {&state->gate, (size_t)max_slots * 8192 * 2}, {&state->up, (size_t)max_slots * 8192 * 2},
        {&state->raw, (size_t)padded * 262144 * 4}, {&state->fp8_input, (size_t)padded * 16384}, {&state->fp8_scales, padded * 4},
        {&state->logits, (size_t)max_slots * 262144 * 4}, {&state->position, max_slots * 4}, {&state->next_id, max_slots * 4},
        {&state->partials, 32 * 128 * 512 * 4}, {&state->stats, 32 * 128 * 2 * 4},
        {&state->greedy_partials, 256 * 12}, {&state->results, max_slots * 4 * sizeof(GreedyResult)},
        {&batch->ids, max_slots * 5 * 4}, {&batch->feedback, (size_t)max_slots * 5376 * 2},
        {&state->new_k[0], max_slots * 16 * 256}, {&state->new_v[0], max_slots * 16 * 256},
        {&state->new_ks[0], max_slots * 16 * 4}, {&state->new_vs[0], max_slots * 16 * 4},
        {&state->new_k[1], max_slots * 4 * 512}, {&state->new_v[1], max_slots * 4 * 512},
        {&state->new_ks[1], max_slots * 4 * 4}, {&state->new_vs[1], max_slots * 4 * 4}};
    for (size_t i = 0; i < sizeof(buffers) / sizeof(buffers[0]); i++)
        if (!rtx_gpu_allocate(engine, buffers[i].pointer, buffers[i].bytes, error))
            goto fail;
    const Matrix *matrices[23] = {&state->pre, &state->post, &state->head};
    uint32_t matrix_count = 3;
    for (uint32_t i = 0; i < 4; i++)
    {
        const Layer *layer = &state->layers[i];
        matrices[matrix_count++] = &layer->q;
        matrices[matrix_count++] = &layer->o;
        matrices[matrix_count++] = &layer->gate;
        matrices[matrix_count++] = &layer->up;
        matrices[matrix_count++] = &layer->down;
    }
    if (!rtx_gpu_ok(cuMemsetD8Async(state->q, 0, (size_t)max_slots * 16384 * 2, engine->execution.stream), error, "initialize batch assistant warmup"))
        goto fail;
    for (uint32_t rows = 1; rows <= max_slots; rows++)
        for (uint32_t i = 0; i < matrix_count; i++)
            if (!fp8_matmul(state, matrices[i], state->q, state->raw, rows, error))
                goto fail;
    if (!rtx_gpu_ok(cuStreamSynchronize(engine->execution.stream), error, "prepare batch assistant GEMMs"))
        goto fail;
    return batch;
fail:
    rtx_assistant_batch_close(batch);
    return NULL;
}

static bool batch_same_cache(const Layer *a, const Layer *b)
{
    return a->cache_k == b->cache_k && a->cache_v == b->cache_v && a->cache_ks == b->cache_ks && a->cache_vs == b->cache_vs &&
        a->heads == b->heads && a->dim == b->dim && a->capacity == b->capacity && a->window == b->window;
}

/* Reserve each packed lane before serving. A change of batch membership
 * must not allocate retention storage midway through an answer. */
bool rtx_assistant_batch_reserve(RtxAssistantBatch *batch, size_t pin_count, RtxError *error)
{
    if (batch == NULL || batch->window == 0) return true;
    if (pin_count >= UINT32_MAX)
    {
        rtx_error(error, "Too many assistant retention pins");
        return false;
    }
    uint32_t capacity = (uint32_t)pin_count + 1;
    bool grow = false;
    for (uint32_t i = 0; i < batch->max_slots; i++)
        grow = grow || batch->retained_capacity[i] < capacity;
    if (!grow) return true;
    RtxEngine *engine = batch->state.engine;
    if (!rtx_gpu_ok(cuStreamSynchronize(engine->execution.stream), error, "reserve assistant retention storage"))
        return false;
    batch_destroy_graphs(batch);
    for (uint32_t i = 0; i < batch->max_slots; i++)
    {
        if (batch->retained_capacity[i] >= capacity) continue;
        if (batch->retained[i] != 0) cuMemFree(batch->retained[i]);
        if (batch->host_retained[i] != NULL) cuMemFreeHost(batch->host_retained[i]);
        batch->retained[i] = 0;
        batch->host_retained[i] = NULL;
        batch->retained_capacity[i] = 0;
        if (!rtx_gpu_ok(cuMemAlloc(&batch->retained[i], (size_t)capacity * 4), error, "allocate batch retention pins") ||
            !rtx_gpu_ok(cuMemHostAlloc((void **)&batch->host_retained[i], (size_t)capacity * 4,
                CU_MEMHOSTALLOC_PORTABLE), error, "allocate batch retention staging"))
            return false;
        batch->retained_capacity[i] = capacity;
    }
    return true;
}

static bool batch_prepare_inputs(RtxAssistantBatch *batch, const RtxAssistantBatchSlot *slots,
    uint32_t slot_count, RtxError *error)
{
    if (batch == NULL || slots == NULL || slot_count == 0 || slot_count > batch->max_slots)
    {
        rtx_error(error, "Invalid batch assistant slots or draft count");
        return false;
    }
    bool changed = slot_count != batch->slot_count;
    for (uint32_t slot = 0; slot < slot_count; slot++)
    {
        if (slots[slot].layers == NULL || slots[slot].feedback == 0 || slots[slot].pending == 0 || slots[slot].verify_ids == 0 || slots[slot].processed == 0)
        {
            rtx_error(error, "Invalid batch assistant slot buffers");
            return false;
        }
        if (batch->window != 0)
        {
            if (slots[slot].assistant_pin_count > slots[slot].processed ||
                (slots[slot].assistant_pin_count != 0 && slots[slot].assistant_pins == NULL))
            {
                rtx_error(error, "Invalid batch assistant retention pins");
                return false;
            }
            for (size_t i = 0; i < slots[slot].assistant_pin_count; i++)
                if (slots[slot].assistant_pins[i] >= slots[slot].processed ||
                    (i != 0 && slots[slot].assistant_pins[i - 1] >= slots[slot].assistant_pins[i]))
                {
                    rtx_error(error, "Batch assistant pins must be sorted unique prior target positions");
                    return false;
                }
            changed = changed || batch->retained_capacity[slot] < slots[slot].assistant_pin_count + 1;
        }
        for (uint32_t type = 0; type < 2; type++)
        {
            const Layer *layer = &slots[slot].layers[58 + type];
            if (layer->heads != (type == 0 ? 16U : 4U) || layer->dim != (type == 0 ? 256U : 512U) ||
                layer->window != (type == 0 ? 1024U : 0U) || layer->capacity < (type == 0 ? 1024U : slots[slot].processed) ||
                layer->cache_k == 0 || layer->cache_v == 0 || layer->cache_ks == 0 || layer->cache_vs == 0)
            {
                rtx_error(error, "Invalid batch assistant private target KV geometry");
                return false;
            }
            changed = changed || !batch_same_cache(layer, &batch->caches[slot][type]);
        }
    }
    RtxAssistant *state = &batch->state;
    RtxEngine *engine = state->engine;
    if (batch->retained_pending && !rtx_gpu_ok(cuEventSynchronize(batch->retained_uploaded), error, "reuse batch retention staging"))
        return false;
    if (changed)
    {
        if (!rtx_gpu_ok(cuStreamSynchronize(engine->execution.stream), error, "rebind batch assistant graphs"))
            return false;
        batch_destroy_graphs(batch);
        for (uint32_t slot = 0; slot < slot_count; slot++)
            for (uint32_t type = 0; type < 2; type++)
                batch->caches[slot][type] = slots[slot].layers[58 + type];
        batch->slot_count = slot_count;
    }
    for (uint32_t slot = 0; slot < slot_count; slot++)
    {
        uint32_t position = slots[slot].processed - 1;
        if (batch->window != 0)
        {
            uint32_t capacity = (uint32_t)slots[slot].assistant_pin_count + 1;
            if (batch->retained_capacity[slot] < capacity)
            {
                if (batch->retained[slot] != 0) cuMemFree(batch->retained[slot]);
                if (batch->host_retained[slot] != NULL) cuMemFreeHost(batch->host_retained[slot]);
                batch->retained[slot] = 0;
                batch->host_retained[slot] = NULL;
                batch->retained_capacity[slot] = 0;
                if (!rtx_gpu_ok(cuMemAlloc(&batch->retained[slot], (size_t)capacity * 4), error, "allocate batch retention pins") ||
                    !rtx_gpu_ok(cuMemHostAlloc((void **)&batch->host_retained[slot], (size_t)capacity * 4,
                        CU_MEMHOSTALLOC_PORTABLE), error, "allocate batch retention staging"))
                    return false;
                batch->retained_capacity[slot] = capacity;
            }
            uint32_t first = slots[slot].processed > batch->window ? slots[slot].processed - batch->window : 0;
            uint32_t pins = 0;
            while (pins < slots[slot].assistant_pin_count && slots[slot].assistant_pins[pins] < first)
            {
                batch->host_retained[slot][pins + 1] = slots[slot].assistant_pins[pins];
                pins++;
            }
            batch->host_retained[slot][0] = pins;
            if (!rtx_gpu_ok(cuMemcpyHtoDAsync(batch->retained[slot], batch->host_retained[slot],
                    ((size_t)pins + 1) * 4, engine->execution.stream), error, "upload batch retention pins"))
                return false;
        }
        if (!rtx_gpu_ok(cuMemsetD32Async(state->position + slot * 4, position, 1, engine->execution.stream), error, "set batch assistant position") ||
            !rtx_gpu_ok(cuMemcpyDtoDAsync(state->next_id + slot * 4, slots[slot].pending, 4, engine->execution.stream), error, "batch assistant pending ID") ||
            !rtx_gpu_ok(cuMemcpyDtoDAsync(batch->ids + slot * 5 * 4, slots[slot].pending, 4, engine->execution.stream), error, "batch assistant verifier root") ||
            !rtx_gpu_ok(cuMemcpyDtoDAsync(state->combined + ((CUdeviceptr)slot * 10752 + 5376) * 2,
                slots[slot].feedback, 5376 * 2, engine->execution.stream), error, "batch assistant initial feedback"))
            return false;
        for (uint32_t type = 0; type < 2; type++)
        {
            const Layer *layer = &batch->caches[slot][type];
            uint32_t key = type == 0 ? position % layer->capacity : position;
            size_t bytes = (size_t)layer->heads * layer->dim;
            CUdeviceptr tail = (CUdeviceptr)slot * bytes, scales = (CUdeviceptr)slot * layer->heads * 4;
            if (!rtx_gpu_ok(cuMemcpyDtoDAsync(state->new_k[type] + tail, layer->cache_k + (CUdeviceptr)key * bytes, bytes, engine->execution.stream), error, "batch assistant K tail") ||
                !rtx_gpu_ok(cuMemcpyDtoDAsync(state->new_v[type] + tail, layer->cache_v + (CUdeviceptr)key * bytes, bytes, engine->execution.stream), error, "batch assistant V tail") ||
                !rtx_gpu_ok(cuMemcpyDtoDAsync(state->new_ks[type] + scales, layer->cache_ks + (CUdeviceptr)key * layer->heads * 4, layer->heads * 4, engine->execution.stream), error, "batch assistant K scales") ||
                !rtx_gpu_ok(cuMemcpyDtoDAsync(state->new_vs[type] + scales, layer->cache_vs + (CUdeviceptr)key * layer->heads * 4, layer->heads * 4, engine->execution.stream), error, "batch assistant V scales"))
                return false;
        }
    }
    if (batch->window != 0)
    {
        if (!rtx_gpu_ok(cuEventRecord(batch->retained_uploaded, engine->execution.stream), error, "record retention upload fence"))
            return false;
        batch->retained_pending = true;
    }
    return true;
}

bool rtx_assistant_batch_propose(RtxAssistantBatch *batch, const RtxAssistantBatchSlot *slots,
    uint32_t slot_count, uint32_t drafts, RtxError *error)
{
    if (batch == NULL || drafts == 0 || drafts > 4 || !batch_prepare_inputs(batch, slots, slot_count, error))
    {
        if (batch == NULL || drafts == 0 || drafts > 4)
            rtx_error(error, "Invalid linear batch assistant profile or draft count");
        return false;
    }
    RtxEngine *engine = batch->state.engine;
    CUgraphExec *executable = &batch->executables[drafts - 1];
    if (*executable == NULL)
    {
        uint8_t *retry_rounds = &batch->graph_retry_rounds[slot_count - 1][drafts - 1];
        if (*retry_rounds != 0)
            --*retry_rounds;
        else if (!batch_capture(batch, drafts, retry_rounds, error))
            return false;
    }
    bool submitted = *executable != NULL ?
        rtx_gpu_ok(cuGraphLaunch(*executable, engine->execution.stream), error, "launch batch assistant proposals") :
        batch_run(batch, drafts, error);
    if (!submitted)
        return false;
    for (uint32_t slot = 0; slot < slot_count; slot++)
        if (!rtx_gpu_ok(cuMemcpyDtoDAsync(slots[slot].verify_ids, batch->ids + slot * 5 * 4, (drafts + 1) * 4, engine->execution.stream),
                error, "copy batch assistant verifier IDs"))
            return false;
    return true;
}

CUdeviceptr rtx_assistant_batch_results(const RtxAssistantBatch *batch, uint32_t slot)
{
    return batch == NULL || slot >= batch->max_slots ? 0 : batch->state.results + (CUdeviceptr)slot * 4 * sizeof(GreedyResult);
}

void rtx_assistant_batch_close(RtxAssistantBatch *batch)
{
    if (batch == NULL)
        return;
    cuStreamSynchronize(batch->state.engine->execution.stream);
    batch_destroy_graphs(batch);
    if (batch->retained_uploaded != NULL) cuEventDestroy(batch->retained_uploaded);
    for (uint32_t slot = 0; slot < 8; slot++)
    {
        if (batch->retained[slot] != 0) cuMemFree(batch->retained[slot]);
        if (batch->host_retained[slot] != NULL) cuMemFreeHost(batch->host_retained[slot]);
    }
    if (batch->retained_attention_module != NULL) cuModuleUnload(batch->retained_attention_module);
    /* Device scratch follows the existing engine allocation-table ownership. */
    free(batch);
}
