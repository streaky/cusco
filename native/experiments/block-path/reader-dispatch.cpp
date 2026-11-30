// GNU ld --wrap intercepts only the flash dispatch in our private b10273 backend.
#include "block-path.h"

extern "C" void __real__Z24ggml_cuda_flash_attn_extR25ggml_backend_cuda_contextP11ggml_tensor(
    ggml_backend_cuda_context &, ggml_tensor *);
extern "C" void __wrap__Z24ggml_cuda_flash_attn_extR25ggml_backend_cuda_contextP11ggml_tensor(
    ggml_backend_cuda_context &, ggml_tensor *);

extern "C" void __wrap__Z24ggml_cuda_flash_attn_extR25ggml_backend_cuda_contextP11ggml_tensor(
    ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if (!cusco_paged_attention(ctx, dst)) {
        __real__Z24ggml_cuda_flash_attn_extR25ggml_backend_cuda_contextP11ggml_tensor(ctx, dst);
    }
}
