#include "common.cuh"

#if defined(FLASH_ATTN_AVAILABLE) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include "fattn-common.cuh"

#include <cstdint>
#include <cstring>

namespace cusco_paged {

#include "cusco-fattn-selector.inc"

#define DECLARE_TILE(D) void launch_tile_##D(ggml_backend_cuda_context &, ggml_tensor *);
#define DECLARE_MMA(D)  void launch_mma_##D(ggml_backend_cuda_context &, ggml_tensor *);
#define DECLARE_VEC(D)  void launch_vec_##D(ggml_backend_cuda_context &, ggml_tensor *);
CUSCO_TILE_HEADS(DECLARE_TILE)
CUSCO_MMA_HEADS(DECLARE_MMA)
CUSCO_VEC_HEADS(DECLARE_VEC)
#undef DECLARE_TILE
#undef DECLARE_MMA
#undef DECLARE_VEC

} // namespace cusco_paged

bool cusco_paged_supports_shape(int device, uint32_t head_k, uint32_t head_v, uint32_t gqa, float softcap) {
    const auto cc = ggml_cuda_info().devices[device].cc;
    // The Pascal paged tile/vector path fails the fresh-prefill parity proof
    // on sm_61. Keep pre-Volta devices on the stock snapshot path.
    if (ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_VOLTA || head_k != head_v || !gqa) {
        return false;
    }
    // The D512 MMA specialization needs aligned GQA groups of 4 or 8.
    if (head_k == 512 && gqa % 4 != 0) {
        return false;
    }
    if (softcap != 0.0f) {
        switch (head_k) {
#define SUPPORT_SOFTCAP(D) case D: return true;
            CUSCO_SOFTCAP_HEADS(SUPPORT_SOFTCAP)
#undef SUPPORT_SOFTCAP
            default: return false;
        }
    }
    switch (head_k) {
#define SUPPORT_HEAD(D) case D: return true;
        CUSCO_TILE_HEADS(SUPPORT_HEAD)
#undef SUPPORT_HEAD
        default: return false;
    }
}

namespace cusco_paged {

using launcher = void (*)(ggml_backend_cuda_context &, ggml_tensor *);

static launcher select_launch(int device, const ggml_tensor * dst) {
    const auto * q = dst->src[0];
    const auto * k = dst->src[1];
    const auto * v = dst->src[2];
    const auto * mask = dst->src[3];
    const auto * table = dst->src[5];
    if (!q || !k || !v || !mask || !table || dst->type != GGML_TYPE_F32 ||
            q->type != GGML_TYPE_F32 || k->type != GGML_TYPE_F16 || v->type != GGML_TYPE_F16 ||
            mask->type != GGML_TYPE_F16 || table->type != GGML_TYPE_I32 ||
            q->ne[0] != k->ne[0] || k->ne[1] != v->ne[1] || k->ne[2] <= 0 || k->ne[2] != v->ne[2] ||
            q->ne[1] <= 0 || q->ne[2] % k->ne[2] != 0 || q->ne[3] != 1 || k->ne[3] != 1 || v->ne[3] != 1 ||
            mask->ne[0] <= 0 || mask->ne[0] > k->ne[1] || mask->ne[0] % FATTN_KQ_STRIDE != 0 ||
            mask->ne[1] != q->ne[1] || mask->ne[2] != 1 || mask->ne[3] != 1 ||
            table->ne[0] != 2 + k->ne[1] || !ggml_is_contiguous(table) || !ggml_is_vector(table)) {
        return nullptr;
    }
    for (const auto * t : {q, k, v, mask}) {
        if (t->nb[0] != ggml_type_size(t->type)) {
            return nullptr;
        }
        for (int i = 1; i < GGML_MAX_DIMS; ++i) {
            if (t->nb[i] % 16 != 0) {
                return nullptr;
            }
        }
    }
    float max_bias, softcap;
    std::memcpy(&max_bias, dst->op_params + 1, sizeof(max_bias));
    std::memcpy(&softcap, dst->op_params + 2, sizeof(softcap));
    if (max_bias != 0.0f || !cusco_paged_supports_shape(device, k->ne[0], v->ne[0], q->ne[2]/k->ne[2], softcap)) {
        return nullptr;
    }

    switch (ggml_cuda_get_best_fattn_kernel(device, dst)) {
        case BEST_FATTN_KERNEL_TILE:
            switch (q->ne[0]) {
#define SELECT_TILE(D) case D: return launch_tile_##D;
                CUSCO_TILE_HEADS(SELECT_TILE)
#undef SELECT_TILE
            }
            break;
        case BEST_FATTN_KERNEL_MMA_F16:
            switch (q->ne[0]) {
#define SELECT_MMA(D) case D: return launch_mma_##D;
                CUSCO_MMA_HEADS(SELECT_MMA)
#undef SELECT_MMA
            }
            break;
        case BEST_FATTN_KERNEL_VEC:
            switch (q->ne[0]) {
#define SELECT_VEC(D) case D: return launch_vec_##D;
                CUSCO_VEC_HEADS(SELECT_VEC)
#undef SELECT_VEC
            }
            break;
        default:
            break;
    }
    return nullptr;
}

} // namespace cusco_paged

bool cusco_paged_supports_op(int device, const ggml_tensor * dst) {
    return cusco_paged::select_launch(device, dst) != nullptr;
}

void cusco_paged_attention(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const auto launch = cusco_paged::select_launch(ctx.device, dst);
    GGML_ASSERT(launch && "paged attention was not admitted by this CUDA device");
    launch(ctx, dst);
}
#endif
