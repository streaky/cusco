#include "common.cuh"

#ifdef FLASH_ATTN_AVAILABLE
#include "convert.cuh"
#include "mma.cuh"
#include "vecdotq.cuh"

#include <cstdint>
#include <cstring>

namespace cusco_paged {

struct cusco_page_map {
    const uint32_t * table;

    __device__ __forceinline__ uint32_t row(uint32_t logical) const {
        // Masked padding has no physical reservation. Read a valid row so the
        // stock multiply and softmax never consume unallocated or stale values.
        logical = logical < table[0] ? logical : 0;
        const auto * entries = table + 2;
        return table[1] ? entries[logical] : (entries[logical >> 6] << 6) | (logical & 63u);
    }
};

struct cusco_kv_rows {
    const half2 * base;
    cusco_page_map map;
    uint32_t first = 0;

    __device__ __forceinline__ cusco_kv_rows offset(uint32_t rows, uint32_t columns = 0) const {
        return {base + columns, map, first + rows};
    }

    __device__ __forceinline__ const half2 * row(uint32_t i, uint32_t stride) const {
        return base + size_t(map.row(first + i)) * stride;
    }
};

#include "cusco-fattn-mma-f16.cuh"
#include "cusco-fattn-tile.cuh"
#include "cusco-fattn-vec.cuh"
#include "cusco-fattn-selector.inc"

// The pinned Volta MMA dispatch uses neither Turing's 8-query column case
// nor the AMD-specific cases. Preserve b10273's column choices.
template<int D, int ncols2>
static void launch_mma(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const auto queries = dst->src[0]->ne[1];
    if (queries <= 16/ncols2) {
        ggml_cuda_flash_attn_ext_mma_f16_case<D, D, 16/ncols2, ncols2>(ctx, dst);
    } else if (queries <= 32/ncols2) {
        ggml_cuda_flash_attn_ext_mma_f16_case<D, D, 32/ncols2, ncols2>(ctx, dst);
    } else {
        ggml_cuda_flash_attn_ext_mma_f16_case<D, D, 64/ncols2, ncols2>(ctx, dst);
    }
}

template<int D>
static void launch_mma(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const auto * q = dst->src[0];
    const auto * k = dst->src[1];
    const auto * mask = dst->src[3];
    const int gqa = q->ne[2] / k->ne[2];
    float max_bias;
    std::memcpy(&max_bias, dst->op_params + 1, sizeof(max_bias));
    bool use_gqa = max_bias == 0.0f && mask->ne[0] % FATTN_KQ_STRIDE == 0;
    for (const ggml_tensor * t : {q, k, static_cast<const ggml_tensor *>(dst->src[2]), mask}) {
        for (int i = 1; i < GGML_MAX_DIMS; ++i) {
            use_gqa &= t->nb[i] % 16 == 0;
        }
    }
    if (use_gqa && gqa % 8 == 0) {
        launch_mma<D, 8>(ctx, dst);
    } else if (use_gqa && gqa % 4 == 0) {
        launch_mma<D, 4>(ctx, dst);
    } else if constexpr (D == 256) {
        if (use_gqa && gqa % 2 == 0) {
            launch_mma<D, 2>(ctx, dst);
        } else {
            launch_mma<D, 1>(ctx, dst);
        }
    } else {
        GGML_ABORT("unsupported D512 Volta paging geometry");
    }
}

} // namespace cusco_paged

void cusco_paged_attention(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    using namespace cusco_paged;
    const auto * q = dst->src[0];
    const auto * k = dst->src[1];
    const auto * v = dst->src[2];
    const auto * mask = dst->src[3];
    const auto * table = dst->src[5];
    const auto d = q->ne[0];
    GGML_ASSERT(ggml_cuda_info().devices[ctx.device].cc == GGML_CUDA_CC_VOLTA);
    GGML_ASSERT(d == 256 || d == 512);
    GGML_ASSERT(q->type == GGML_TYPE_F32 && k->type == GGML_TYPE_F16 && v->type == GGML_TYPE_F16);
    GGML_ASSERT(k->ne[0] == d && v->ne[0] == d && k->ne[1] == v->ne[1]);
    GGML_ASSERT(mask && mask->ne[0] <= k->ne[1] && mask->ne[1] == q->ne[1]);
    GGML_ASSERT(table && table->type == GGML_TYPE_I32 && table->ne[0] == 2 + k->ne[1]);
    GGML_ASSERT(q->ne[3] == 1 && k->ne[3] == 1 && v->ne[3] == 1);

    switch (ggml_cuda_get_best_fattn_kernel(ctx.device, dst)) {
        case BEST_FATTN_KERNEL_TILE:
            if (d == 256) ggml_cuda_flash_attn_ext_tile_case<256, 256>(ctx, dst);
            else          ggml_cuda_flash_attn_ext_tile_case<512, 512>(ctx, dst);
            break;
        case BEST_FATTN_KERNEL_VEC:
            GGML_ASSERT(d == 256);
            ggml_cuda_flash_attn_ext_vec_case<256, GGML_TYPE_F16, GGML_TYPE_F16>(ctx, dst);
            break;
        case BEST_FATTN_KERNEL_MMA_F16:
            if (d == 256) launch_mma<256>(ctx, dst);
            else          launch_mma<512>(ctx, dst);
            break;
        default:
            GGML_ABORT("unsupported stock Volta paging attention");
    }
}
#endif
