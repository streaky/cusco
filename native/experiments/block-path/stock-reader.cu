// Private b10273 stock attention on the PG500 (sm_70). Only global K/V
// fetches use these row views; mask indices and all reductions remain logical.
#include "block-path.h"
#include "common.cuh"

#include <algorithm>
#include <climits>
#include <cstring>
#include <vector>

struct cusco_page_map {
    const unsigned * pages;
    unsigned live;

    __device__ __forceinline__ unsigned row(unsigned logical) const {
        // Use the first live row for masked padding, including rows past the
        // end of the page table. Its K and V are valid regardless of placement.
        logical = logical < live ? logical : 0;
        return (pages[logical >> 6] << 6) | (logical & 63u);
    }
};

struct cusco_kv_rows {
    const half2 * base;
    cusco_page_map map;
    unsigned first = 0;

    __device__ __forceinline__ cusco_kv_rows offset(unsigned rows, unsigned columns = 0) const {
        return {base + columns, map, first + rows};
    }

    __device__ __forceinline__ const half2 * row(unsigned i, unsigned stride) const {
        return base + size_t(map.row(first + i)) * stride;
    }
};

// The copied host launch helpers consume this on the same submission thread.
// The value itself is passed by value as a normal CUDA kernel parameter.
static thread_local cusco_page_map cusco_stock_launch_pages{};

#include "fattn-mma-f16.cuh"
#include "fattn-tile.cuh"
#include "fattn-vec.cuh"
#include "fattn-selector.inc"

namespace {

struct reader_state {
    std::vector<unsigned> host_pages;
    unsigned * device_pages = nullptr;
    size_t device_capacity = 0;
    cudaEvent_t uploaded = nullptr;
    cudaStream_t upload_stream = nullptr;
    int device = -1;
    int tokens = 0;
    unsigned live = 0;
    bool dirty = false;
    bool active = false;
    unsigned long long calls = 0;

    ~reader_state() {
        if (uploaded) {
            cudaEventDestroy(uploaded);
            cudaFree(device_pages);
        }
    }

    void upload(int current_device, cudaStream_t stream) {
        if (device == -1) {
            device = current_device;
            CUDA_CHECK(cudaEventCreateWithFlags(&uploaded, cudaEventDisableTiming));
        }
        GGML_ASSERT(device == current_device);
        if (dirty) {
            if (device_capacity < host_pages.size()) {
                if (device_pages) {
                    CUDA_CHECK(cudaFree(device_pages));
                }
                device_capacity = std::max(host_pages.size(), 2 * device_capacity);
                CUDA_CHECK(cudaMalloc(&device_pages, device_capacity * sizeof(unsigned)));
            }
            CUDA_CHECK(cudaMemcpyAsync(device_pages, host_pages.data(), host_pages.size() * sizeof(unsigned),
                                       cudaMemcpyHostToDevice, stream));
            CUDA_CHECK(cudaEventRecord(uploaded, stream));
            upload_stream = stream;
            dirty = false;
        } else if (stream != upload_stream) {
            CUDA_CHECK(cudaStreamWaitEvent(stream, uploaded, 0));
        }
    }
};

thread_local reader_state reader;

// b10273's Volta branch of ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2
// and its ncols1 switch. Stock's Volta branch does not use the Turing 8-column
// or the AMD-specific cases.
template<int D, int ncols2>
void launch_mma(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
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
void launch_mma(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const auto * q = dst->src[0];
    const auto * k = dst->src[1];
    const auto * mask = dst->src[3];
    const int gqa = q->ne[2] / k->ne[2];
    float max_bias;
    std::memcpy(&max_bias, dst->op_params + 1, sizeof(max_bias));
    bool use_gqa = mask && max_bias == 0.0f && k->ne[1] % FATTN_KQ_STRIDE == 0;
    for (const ggml_tensor * t : {q, k, static_cast<const ggml_tensor *>(dst->src[2]), mask}) {
        if (t) {
            for (int i = 1; i < GGML_MAX_DIMS; ++i) {
                use_gqa &= t->nb[i] % 16 == 0;
            }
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
        GGML_ABORT("unsupported D512 Volta MMA GQA geometry");
    }
}

} // namespace

// Bind and submit from one host thread; the driver completes decode before a
// rebind that changes the device table, and disables CUDA graph capture.
extern "C" __attribute__((visibility("default")))
void cusco_reader_bind(const unsigned * pages, unsigned count, unsigned page_size, int start, int tokens) {
    reader.active = pages != nullptr;
    if (!pages) {
        return;
    }
    GGML_ASSERT(page_size == 64 && start >= 0 && tokens > 0 && start <= INT_MAX - tokens);
    reader.tokens = tokens;
    reader.live = unsigned(start + tokens);
    GGML_ASSERT((reader.live - 1) / 64 < count);
    if (reader.host_pages.size() != count || !std::equal(reader.host_pages.begin(), reader.host_pages.end(), pages)) {
        reader.host_pages.assign(pages, pages + count);
        reader.dirty = true;
    }
}

extern "C" __attribute__((visibility("default"))) unsigned long long cusco_reader_calls() {
    return reader.calls;
}

bool cusco_paged_attention(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if (!reader.active) {
        return false;
    }
    ggml_cuda_set_device(ctx.device);
    GGML_ASSERT(ggml_cuda_info().devices[ctx.device].cc == GGML_CUDA_CC_VOLTA);
    const auto * q = dst->src[0];
    const auto * k = dst->src[1];
    const auto * v = dst->src[2];
    const auto * mask = dst->src[3];
    const auto d = q->ne[0];
    GGML_ASSERT(dst->op == GGML_OP_FLASH_ATTN_EXT && (d == 256 || d == 512));
    GGML_ASSERT(q->type == GGML_TYPE_F32 && k->type == GGML_TYPE_F16 && v->type == GGML_TYPE_F16);
    GGML_ASSERT(k->ne[0] == d && v->ne[0] == d && k->ne[1] == v->ne[1]);
    GGML_ASSERT(mask && mask->ne[0] == k->ne[1] && reader.live <= k->ne[1]);
    GGML_ASSERT(q->ne[1] == reader.tokens && q->ne[3] == 1 && k->ne[3] == 1 && v->ne[3] == 1);

    reader.upload(ctx.device, ctx.stream());
    cusco_stock_launch_pages = {reader.device_pages, reader.live};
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
            GGML_ABORT("unsupported stock page-reader attention");
    }
    ++reader.calls;
    return true;
}
