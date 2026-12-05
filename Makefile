CUDA_HOME ?= /usr/local/cuda
CUDA_LIBDIR ?= $(firstword $(wildcard $(CUDA_HOME)/lib64 $(CUDA_HOME)/lib) $(CUDA_HOME)/lib64)
NVCC ?= $(CUDA_HOME)/bin/nvcc
PTXAS ?= $(CUDA_HOME)/bin/ptxas

CPPFLAGS += -Isrc -isystem "$(CUDA_HOME)/include"
CFLAGS ?= -O3 -g -march=native
CFLAGS += -std=c17 -Wall -Wextra -Wpedantic -pthread
IMAGE_LDLIBS = -lpng -lz -ljpeg -lwebpdemux -lwebp
LDLIBS += -L"$(CUDA_LIBDIR)" -Wl,-rpath,"$(CUDA_LIBDIR)" -L"$(CUDA_LIBDIR)/stubs" -lcuda -l:libcublasLt.so.13 -lm -pthread -ldl $(IMAGE_LDLIBS)

OBJ_DIR = build/production/obj
KERNEL_DIR = build/production/kernels
INFERENCE_NAMES = inference rtx model tokenizer chat tools engine assistant server image image_gpu vision vision_bridge
SUPPORT_NAMES = json json_parse json_write prefix_id http database_client sessions native_input native_stream native_route request_log host_budget status
INFERENCE_OBJECTS = $(addprefix $(OBJ_DIR)/,$(addsuffix .o,$(INFERENCE_NAMES))) $(addprefix build/,$(addsuffix .o,$(SUPPORT_NAMES)))
DATABASE_OBJECTS = build/database.o build/stripe_store.o build/http.o
HEADERS = $(wildcard src/*.h)

VARIANT_KERNELS = $(addprefix $(KERNEL_DIR)/,$(addsuffix .cubin,attention attention_batch verify_attention verify_attention_batch prefill prefill_short prefill_vision))
DIRECT_KERNELS = $(addprefix $(KERNEL_DIR)/,$(addsuffix .cubin,ops mtp batch_tree))
ASSISTANT_KERNEL = $(KERNEL_DIR)/precision_assistant.cubin
CUDA_KERNELS = $(KERNEL_DIR)/vision.cubin $(KERNEL_DIR)/image_resize.cubin
PTX_KERNELS = $(VARIANT_KERNELS) $(DIRECT_KERNELS) $(ASSISTANT_KERNEL)

.PHONY: all production production-kernels clean
.DELETE_ON_ERROR:
all: production
production: build/inference build/database production-kernels
production-kernels: $(PTX_KERNELS) $(CUDA_KERNELS)

build/inference: $(INFERENCE_OBJECTS) | build/image-webp
	$(CC) $(CFLAGS) $(LDFLAGS) $^ $(LDLIBS) -o $@

build/database: $(DATABASE_OBJECTS)
	$(CC) $(CFLAGS) $(LDFLAGS) $^ -lm -o $@

build/image-webp: src/image_webp.c src/image_codec.h Makefile | build
	$(CC) $(CPPFLAGS) $(CFLAGS) $(LDFLAGS) $< $(IMAGE_LDLIBS) -o $@

$(OBJ_DIR)/engine.o: src/batch.c src/dual_batch.c src/kv_cache.c src/kv_transfer.c src/kv_checkpoint.c

$(OBJ_DIR)/%.o: src/%.c $(HEADERS) Makefile | $(OBJ_DIR)
	$(CC) $(CPPFLAGS) $(CFLAGS) -c $< -o $@

build/%.o: src/%.c $(HEADERS) Makefile | build
	$(CC) $(CPPFLAGS) $(CFLAGS) -c $< -o $@

$(KERNEL_DIR)/%.ptx: kernels/%.ptx Makefile | $(KERNEL_DIR)
	$(CC) -E -P -x c $< -o $@

$(KERNEL_DIR)/%_batch.ptx: kernels/%.ptx Makefile | $(KERNEL_DIR)
	$(CC) -E -P -x c -DRTX_ATTENTION_BATCH $< -o $@

$(KERNEL_DIR)/prefill_short.ptx: kernels/prefill.ptx Makefile | $(KERNEL_DIR)
	$(CC) -E -P -x c -DPREFILL_SHORT $< -o $@

$(KERNEL_DIR)/prefill_vision.ptx: kernels/prefill.ptx Makefile | $(KERNEL_DIR)
	$(CC) -E -P -x c -DPREFILL_VISION $< -o $@

$(VARIANT_KERNELS): %.cubin: %.ptx Makefile
$(DIRECT_KERNELS): $(KERNEL_DIR)/%.cubin: kernels/%.ptx Makefile
$(ASSISTANT_KERNEL): kernels/assistant_fp8.ptx Makefile

$(PTX_KERNELS): | $(KERNEL_DIR)
	"$(PTXAS)" -arch=sm_120 -O2 $< -o $@

$(KERNEL_DIR)/vision.cubin: src/vision_shape.h

$(CUDA_KERNELS): $(KERNEL_DIR)/%.cubin: kernels/%.cu Makefile | $(KERNEL_DIR)
	"$(NVCC)" --cubin -arch=sm_120 -O3 $< -o $@

build $(OBJ_DIR) $(KERNEL_DIR):
	mkdir -p $@

clean:
	rm -f build/inference build/database build/image-webp $(INFERENCE_OBJECTS) $(DATABASE_OBJECTS) $(PTX_KERNELS) $(CUDA_KERNELS) $(VARIANT_KERNELS:.cubin=.ptx)
