// Private Gemma4 experiment: the bind and CUDA submission run on the same host
// thread, with one device, no graph capture and a completed decode before rebind.
#include "block-path.h"
#include "ggml-cuda/common.cuh"
#include <math_constants.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

constexpr int warp_size = 32;
constexpr int warps = 4;
constexpr int block_threads = warp_size * warps;
constexpr int split_keys = 128;
constexpr int swa_window = 512;

struct reader_state {
    std::vector<unsigned> host_pages;
    std::vector<unsigned> prefix_max_page;
    unsigned * device_pages = nullptr;
    size_t device_capacity = 0;
    cudaEvent_t uploaded = nullptr;
    cudaStream_t upload_stream = nullptr;
    int device = -1;
    bool dirty = false;
    bool active = false;
    unsigned page_size = 0;
    int page_shift = -1;
    int start = 0;
    int tokens = 0;
    uint64_t last_row = 0;
    unsigned long long calls = 0;

    ~reader_state() {
        if (uploaded) {
            cudaEventDestroy(uploaded);
        }
        if (device_pages) {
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

struct tensor_view {
    const char * data;
    size_t row_stride;
    size_t head_stride;

    template<class T>
    __device__ const T * row(unsigned position, int head) const {
        return reinterpret_cast<const T *>(data + position * row_stride + head * head_stride);
    }
};

static tensor_view view(const ggml_tensor * t) {
    return {static_cast<const char *>(t->data), t->nb[1], t->nb[2]};
}

struct attention_args {
    tensor_view q, k, v;
    const unsigned * pages;
    unsigned page_size;
    int page_shift;
    int start;
    int group_size;
};

// A warp streams one stripe of live keys. Keep its unnormalized value vector
// and online softmax state in registers, then combine the four warp states.
// With partitioning, write the merged state for one key interval to scratch.
template<int D, bool Split>
__global__ void paged_attention(attention_args args, float * dst) {
    constexpr int pairs = D / (2 * warp_size);
    const int head = blockIdx.x;
    const int query = blockIdx.y;
    const int partition = blockIdx.z;
    const int lane = threadIdx.x % warp_size;
    const int warp = threadIdx.x / warp_size;
    const int kv_head = head / args.group_size;
    const int end = args.start + query + 1;
    const int first = D == 256 ? max(0, end - swa_window) : 0;
    const int begin = Split ? first + partition * split_keys : first;
    const int stop = Split ? min(end, begin + split_keys) : end;
    const float2 * q = args.q.row<float2>(query, head);
    float2 q_regs[pairs];
    float2 accum[pairs] = {};
    #pragma unroll
    for (int i = 0; i < pairs; ++i) {
        q_regs[i] = q[i * warp_size + lane];
    }
    float peak = -CUDART_INF_F;
    float total = 0.0f;
    for (int pos = begin + warp; pos < stop; pos += warps) {
        const unsigned logical_page = args.page_shift >= 0 ? unsigned(pos) >> args.page_shift : unsigned(pos) / args.page_size;
        const unsigned row = args.pages[logical_page] * args.page_size + unsigned(pos) - logical_page * args.page_size;
        const half2 * k = args.k.row<half2>(row, kv_head);
        const half2 * v = args.v.row<half2>(row, kv_head);
        float score = 0.0f;
        #pragma unroll
        for (int i = 0; i < pairs; ++i) {
            const float2 key = __half22float2(k[i * warp_size + lane]);
            score = fmaf(q_regs[i].x, key.x, score);
            score = fmaf(q_regs[i].y, key.y, score);
        }
        #pragma unroll
        for (int delta = warp_size / 2; delta > 0; delta /= 2) {
            score += __shfl_down_sync(0xffffffffu, score, delta);
        }
        score = __shfl_sync(0xffffffffu, score, 0);

        if (score > peak) {
            const float scale = __expf(peak - score);
            peak = score;
            total = fmaf(total, scale, 1.0f);
            #pragma unroll
            for (int i = 0; i < pairs; ++i) {
                const float2 value = __half22float2(v[i * warp_size + lane]);
                accum[i].x = fmaf(accum[i].x, scale, value.x);
                accum[i].y = fmaf(accum[i].y, scale, value.y);
            }
        } else {
            const float weight = __expf(score - peak);
            total += weight;
            #pragma unroll
            for (int i = 0; i < pairs; ++i) {
                const float2 value = __half22float2(v[i * warp_size + lane]);
                accum[i].x = fmaf(weight, value.x, accum[i].x);
                accum[i].y = fmaf(weight, value.y, accum[i].y);
            }
        }
    }

    __shared__ float2 values[warps][D / 2];
    __shared__ float peaks[warps], totals[warps], weights[warps];
    #pragma unroll
    for (int i = 0; i < pairs; ++i) {
        values[warp][i * warp_size + lane] = accum[i];
    }
    if (lane == 0) {
        peaks[warp] = peak;
        totals[warp] = total;
    }
    __syncthreads();

    const size_t output_index = size_t(query) * gridDim.x + head;
    float * out = Split ? dst + (output_index * gridDim.z + partition) * (D + 2) : dst + output_index * D;
    if (threadIdx.x == 0) {
        float max_peak = -CUDART_INF_F;
        #pragma unroll
        for (int w = 0; w < warps; ++w) {
            max_peak = fmaxf(max_peak, peaks[w]);
        }
        float sum = 0.0f;
        #pragma unroll
        for (int w = 0; w < warps; ++w) {
            weights[w] = totals[w] > 0.0f ? __expf(peaks[w] - max_peak) : 0.0f;
            sum = fmaf(totals[w], weights[w], sum);
        }
        if (Split) {
            out[D] = max_peak;
            out[D + 1] = sum;
        } else {
            const float inv_sum = 1.0f / sum;
            #pragma unroll
            for (int w = 0; w < warps; ++w) {
                weights[w] *= inv_sum;
            }
        }
    }
    __syncthreads();

    for (int i = threadIdx.x; i < D / 2; i += block_threads) {
        float2 acc = {};
        #pragma unroll
        for (int w = 0; w < warps; ++w) {
            acc.x = fmaf(weights[w], values[w][i].x, acc.x);
            acc.y = fmaf(weights[w], values[w][i].y, acc.y);
        }
        reinterpret_cast<float2 *>(out)[i] = acc;
    }
}

template<int D>
__global__ void merge_partitions(const float * scratch, float * dst, int partitions) {
    const size_t idx = size_t(blockIdx.y) * gridDim.x + blockIdx.x;
    const float * parts = scratch + idx * partitions * (D + 2);
    extern __shared__ float weights[];
    if (threadIdx.x == 0) {
        float peak = -CUDART_INF_F;
        for (int p = 0; p < partitions; ++p) {
            peak = fmaxf(peak, parts[p * (D + 2) + D]);
        }
        float sum = 0.0f;
        for (int p = 0; p < partitions; ++p) {
            const float total = parts[p * (D + 2) + D + 1];
            weights[p] = total > 0.0f ? __expf(parts[p * (D + 2) + D] - peak) : 0.0f;
            sum = fmaf(total, weights[p], sum);
        }
        const float inv_sum = 1.0f / sum;
        for (int p = 0; p < partitions; ++p) {
            weights[p] *= inv_sum;
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < D; i += block_threads) {
        float value = 0.0f;
        for (int p = 0; p < partitions; ++p) {
            value = fmaf(weights[p], parts[p * (D + 2) + i], value);
        }
        dst[idx * D + i] = value;
    }
}

template<int D>
void launch(ggml_backend_cuda_context & ctx, cudaStream_t stream, const attention_args & args,
            unsigned heads, unsigned tokens, float * dst) {
    const int end = args.start + tokens;
    const int keys = D == 256 ? std::min(end, swa_window) : end;
    // Decode has few query/head blocks; split its key interval to expose more
    // parallelism. Prefill already has enough independent queries to fill the GPU.
    if (tokens <= 8 && keys > split_keys) {
        const int partitions = (keys - 1) / split_keys + 1;
        ggml_cuda_pool_alloc<float> scratch(ctx.pool(), size_t(heads) * tokens * partitions * (D + 2));
        paged_attention<D, true><<<dim3(heads, tokens, partitions), block_threads, 0, stream>>>(args, scratch.get());
        CUDA_CHECK(cudaGetLastError());
        merge_partitions<D><<<dim3(heads, tokens), block_threads, partitions * sizeof(float), stream>>>(
                scratch.get(), dst, partitions);
    } else {
        paged_attention<D, false><<<dim3(heads, tokens), block_threads, 0, stream>>>(args, dst);
    }
    CUDA_CHECK(cudaGetLastError());
}

static bool aligned_view(const ggml_tensor * t, size_t scalar, size_t pair) {
    return t && t->data && t->ne[3] == 1 && t->nb[0] == scalar &&
           reinterpret_cast<uintptr_t>(t->data) % pair == 0 && t->nb[1] % pair == 0 && t->nb[2] % pair == 0;
}

#include "reader-oracle.inc"

} // namespace

extern "C" __attribute__((visibility("default")))
void cusco_reader_bind(const unsigned * pages, unsigned count, unsigned page_size, int start, int tokens) {
    reader.active = pages != nullptr;
    if (!pages) {
        return;
    }
    GGML_ASSERT(count > 0 && page_size > 0 && start >= 0 && tokens > 0 && start <= INT_MAX - tokens);
    const unsigned last = start + tokens - 1;
    const unsigned last_page = last / page_size;
    GGML_ASSERT(last_page < count);
    if (reader.host_pages.size() != count || !std::equal(reader.host_pages.begin(), reader.host_pages.end(), pages)) {
        reader.host_pages.assign(pages, pages + count);
        reader.prefix_max_page.resize(count);
        unsigned largest = 0;
        for (unsigned p = 0; p < count; ++p) {
            largest = std::max(largest, pages[p]);
            reader.prefix_max_page[p] = largest;
        }
        reader.dirty = true;
    }
    reader.page_size = page_size;
    reader.page_shift = (page_size & (page_size - 1)) == 0 ? __builtin_ctz(page_size) : -1;
    reader.start = start;
    reader.tokens = tokens;
    reader.last_row = uint64_t(pages[last_page]) * page_size + last % page_size;
    if (last_page > 0) {
        reader.last_row = std::max(reader.last_row, (uint64_t(reader.prefix_max_page[last_page - 1]) + 1) * page_size - 1);
    }
    GGML_ASSERT(reader.last_row <= UINT_MAX);
}

extern "C" __attribute__((visibility("default"))) unsigned long long cusco_reader_calls() {
    return reader.calls;
}

extern "C" __attribute__((visibility("default"))) void cusco_reader_audit(bool enable) {
    if (!enable) GGML_ASSERT(audited == 15);
    audit_reader = enable;
}

bool cusco_paged_attention(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if (!reader.active) {
        return false;
    }
    GGML_ASSERT(dst->op == GGML_OP_FLASH_ATTN_EXT && dst->src[4] == nullptr);
    const auto * q = dst->src[0];
    const auto * k = dst->src[1];
    const auto * v = dst->src[2];
    const auto * mask = dst->src[3];
    GGML_ASSERT(aligned_view(q, sizeof(float), sizeof(float2)) && q->type == GGML_TYPE_F32);
    GGML_ASSERT(aligned_view(k, sizeof(half), sizeof(half2)) && k->type == GGML_TYPE_F16);
    GGML_ASSERT(aligned_view(v, sizeof(half), sizeof(half2)) && v->type == GGML_TYPE_F16);
    GGML_ASSERT(mask && mask->type == GGML_TYPE_F16 && mask->ne[2] == 1 && mask->ne[3] == 1);
    GGML_ASSERT(aligned_view(dst, sizeof(float), sizeof(float2)) && dst->type == GGML_TYPE_F32 && ggml_is_contiguous(dst));
    float params[3];
    std::memcpy(params, dst->op_params, sizeof(params));
    GGML_ASSERT(params[0] == 1.0f && params[1] == 0.0f && params[2] == 0.0f &&
                ggml_flash_attn_ext_get_prec(dst) == GGML_PREC_F32);

    const auto d = k->ne[0];
    GGML_ASSERT((d == 256 || d == 512) && q->ne[0] == d && v->ne[0] == d && dst->ne[0] == d);
    GGML_ASSERT(q->ne[1] == reader.tokens && dst->ne[2] == reader.tokens && q->ne[2] == dst->ne[1]);
    GGML_ASSERT(k->ne[2] > 0 && k->ne[2] == v->ne[2] && q->ne[2] % k->ne[2] == 0);
    GGML_ASSERT(q->ne[2] > 0 && k->ne[1] > 0 && k->ne[1] == v->ne[1] && reader.last_row < uint64_t(k->ne[1]));

    const auto stream = ctx.stream();
    reader.upload(ctx.device, stream);
    const attention_args args{view(q), view(k), view(v), reader.device_pages,
                              reader.page_size, reader.page_shift, reader.start, int(q->ne[2] / k->ne[2])};
    if (d == 256) {
        launch<256>(ctx, stream, args, q->ne[2], q->ne[1], static_cast<float *>(dst->data));
    } else {
        launch<512>(ctx, stream, args, q->ne[2], q->ne[1], static_cast<float *>(dst->data));
    }
    if (audit_reader) audit_attention(q, k, v, dst, stream);
    ++reader.calls;
    return true;
}
