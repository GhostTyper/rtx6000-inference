# Gemma 4 inference on RTX PRO 6000 Blackwell

We built this for our inference cluster. Each inference VM shares a NUMA node with two RTX PRO 6000 Blackwell GPUs. With four 100 Gb/s links per host, we can move a conversation checkpoint with over 200,000 tokens between hosts in under four seconds.

The C runtime routes prefill and decode across the pair and serves up to eight Gemma 4 31B IT requests concurrently with FP8 weights and four-token speculative decoding. An external scheduler can read VM load and move a conversation through the included checkpoint store. [HTTP protocol](PROTOCOL.md)

## Build and download

On Linux, build for the host CPU with GNU Make, C17 and CUDA-compatible C++ compilers, CUDA Toolkit 13 (nvcc, ptxas, cuBLASLt), the NVIDIA driver and development headers for libjpeg, libpng, zlib and libwebp. Set `CUDA_HOME` if the toolkit is outside `/usr/local/cuda`. Use the Hugging Face CLI (`hf`) for downloads.

```sh
make -j"$(nproc)"
hf download RedHatAI/gemma-4-31B-it-FP8-dynamic --revision 260f2143947c491ee6c2885706df5564d80473b7 \
  --include config.json --include '*.safetensors*' --include tokenizer.json --local-dir assets/model
hf download google/gemma-4-31B-it-assistant --revision 627c5ec1458b9086b841a91e0512fd31fd2fbbf1 \
  config.json model.safetensors --local-dir assets/assistant
ln -s model assets/canonical-tokenizer
```

## Run

Both services serve unauthenticated HTTP on port 80. Run them on separate private hosts with permission to bind that port. Allow 32 GiB of RAM headroom on the inference VM. The store caches up to 32 GiB in RAM.

```sh
# On the store host, choose two directories owned by the service user
make build/database
mkdir -p -m 700 /mnt/nvme0/checkpoints /mnt/nvme1/checkpoints
build/database /mnt/nvme0/checkpoints /mnt/nvme1/checkpoints
```

```sh
# On the inference VM, replace the example IPs (checkpoint store, then prefix store)
CUDA_VISIBLE_DEVICES=0,1 build/inference 192.0.2.10 192.0.2.10
```

```sh
# From the inference VM
curl -N http://localhost/inference -H 'Content-Type: application/json' -d '{"text":"Hello"}'
```
