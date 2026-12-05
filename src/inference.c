#define _POSIX_C_SOURCE 200809L
#include "engine.h"
#include "prefix_id.h"
#include "server.h"

#include <arpa/inet.h>
#include <cuda.h>
#include <limits.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

static bool ip_address_valid(const char *value)
{
    struct in6_addr address;
    return inet_pton(AF_INET, value, &address) == 1 || inet_pton(AF_INET6, value, &address) == 1;
}

int main(int argc, char **argv)
{
    const char *usage = "Usage\n  inference <checkpoint-ip> <prefix-ip>";
    if (argc == 1)
    {
        puts(usage);
        puts("\nExample\n  inference 192.0.2.10 192.0.2.11\n\n"
            "Serves gemma4-31b-fp8 on HTTP port 80 and connects to both databases on HTTP port 80.\n"
            "Pass literal IPv4 or IPv6 addresses for the continuation checkpoint and shared start-prefix databases.\n"
            "Both addresses may point to the same database.\n"
            "Uses exactly two visible CUDA GPUs. The GPU with higher PCIe bandwidth handles decode and the other handles prefill.\n"
            "Supports up to 8 parallel requests with linear MTP4 over the last 8192 tokens plus system and tool tokens.\n"
            "Linux schedules the CPU workers within the process's allowed CPU set.\n"
            "The context holds 262144 tokens. Output defaults to 65536 tokens, capped by the remaining context.\n"
            "If fewer than 16384 tokens remain, set an explicit output limit of at least 64 within the available space.\n"
            "Checkpoint caching leaves 32 GiB of available system RAM. SIGINT and SIGTERM drain requests and save conversations.\n"
            "Loads assets/model, assets/assistant and assets/canonical-tokenizer from the project directory.");
        return 0;
    }
    if (argc != 3 || !ip_address_valid(argv[1]) || !ip_address_valid(argv[2]))
    {
        puts("Expected two literal IPv4 or IPv6 addresses.\n");
        puts(usage);
        return 2;
    }

    /* The CUDA runtime and engine share this process's logging destination. */
    if (dup2(STDOUT_FILENO, STDERR_FILENO) == -1)
    {
        puts("Cannot route diagnostics to standard output");
        return 1;
    }
    setvbuf(stdout, NULL, _IOLBF, 0);

    int count = 0;
    CUresult cuda_status = cuInit(0);
    if (cuda_status == CUDA_SUCCESS)
        cuda_status = cuDeviceGetCount(&count);
    if (cuda_status != CUDA_SUCCESS && cuda_status != CUDA_ERROR_NO_DEVICE)
    {
        const char *message = NULL;
        cuGetErrorString(cuda_status, &message);
        printf("Cannot initialize visible CUDA devices (%d)%s%s\n", (int)cuda_status, message != NULL ? ": " : "", message != NULL ? message : "");
        return 1;
    }
    if (count != 2)
    {
        printf("Inference requires exactly two visible CUDA GPUs, found %d\n", count);
        return 1;
    }

    char executable[PATH_MAX], kernel_directory[PATH_MAX], tokenizer_directory[PATH_MAX], model_directory[PATH_MAX], assistant_directory[PATH_MAX];
    ssize_t length = readlink("/proc/self/exe", executable, sizeof(executable) - 1);
    if (length < 0 || (size_t)length >= sizeof(executable) - 1)
    {
        puts("Cannot locate the inference executable");
        return 1;
    }
    executable[length] = '\0';
    char *slash = strrchr(executable, '/');
    if (slash == NULL)
    {
        puts("Cannot locate the inference build directory");
        return 1;
    }
    *slash = '\0';
    if (snprintf(kernel_directory, sizeof(kernel_directory), "%s/production/kernels", executable) >= (int)sizeof(kernel_directory) ||
        snprintf(tokenizer_directory, sizeof(tokenizer_directory), "%s/../assets/canonical-tokenizer", executable) >= (int)sizeof(tokenizer_directory) ||
        snprintf(model_directory, sizeof(model_directory), "%s/../assets/model", executable) >= (int)sizeof(model_directory) ||
        snprintf(assistant_directory, sizeof(assistant_directory), "%s/../assets/assistant", executable) >= (int)sizeof(assistant_directory))
    {
        puts("Inference asset path is too long");
        return 1;
    }

    RtxError error = {0};
    RtxEngine *engine = rtx_engine_open_devices_with_model_hook(model_directory, tokenizer_directory, kernel_directory,
        8, -1, -1, rtx_prefix_bind_model, &error);
    if (engine == NULL)
        goto failed;
    bool ready = rtx_engine_enable_mtp(engine, assistant_directory, kernel_directory, 4, &error) &&
        rtx_engine_configure_drafting(engine, 0, 8192, &error) && rtx_engine_enable_parallel(engine, 8, &error);
    int status = ready ? rtx_server_run_database(engine, argv[1], argv[2], &error) : 1;
    rtx_engine_close(engine);
    if (status == 0)
        return 0;

failed:
    puts(error.message[0] != '\0' ? error.message : "Inference server failed");
    return 1;
}
