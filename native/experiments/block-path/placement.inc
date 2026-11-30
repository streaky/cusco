// Included only in the experiment's private copy of llama-kv-cache.cpp.
#include "ggml-backend.h"
#ifdef CUSCO_EXPERIMENT_PAGED_READER
extern "C" void cusco_reader_bind(const unsigned *, unsigned, unsigned, int, int);
#endif

namespace {

struct experiment_binding {
    const unsigned * pages;
    unsigned count;
    unsigned page_size;
    uint32_t capacity = 0;
    llama_seq_id seq = -1;

    uint32_t row(uint32_t pos) const {
        return pages[pos/page_size]*page_size + pos%page_size;
    }

    bool contains(llama_pos pos, uint32_t idx) const {
        return pos >= 0 && uint32_t(pos)/page_size < count && row(pos) == idx;
    }
};

thread_local experiment_binding experiment_path{};
thread_local std::vector<bool> experiment_seen_pages;

bool experiment_gpu_tensor(const ggml_tensor * t) {
    if (!t || !t->data || !t->buffer || ggml_backend_buffer_get_size(t->buffer) == 0 ||
            ggml_backend_buffer_is_host(t->buffer)) {
        return false;
    }
    const auto dev = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(t->buffer));
    if (!dev) {
        return false;
    }
    // Backend devices live in the process registry. Their type is immutable,
    // but querying a CUDA device's type calls cudaGetDeviceProperties.
    static thread_local ggml_backend_dev_t last_device = nullptr;
    static thread_local bool last_is_gpu = false;
    if (dev != last_device) {
        const auto type = ggml_backend_dev_type(dev);
        last_is_gpu = type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU;
        last_device = dev;
    }
    return last_is_gpu;
}

template<class Layers>
llama_kv_cache::slot_info experiment_find_slot(
        const llama_ubatch & ubatch, bool cont, bool shared, uint32_t streams, uint32_t n_swa,
        const std::vector<uint32_t> & seq_to_stream, const llama_kv_cells_vec & all_cells, const Layers & layers) {
    auto & path = experiment_path;
    const char * cache = n_swa == 0 ? "base" : "swa";
    const auto reject = [cache](const char * reason, int64_t detail = -1) -> llama_kv_cache::slot_info {
        LLAMA_LOG_ERROR("cusco_path: cache=%s reject=%s detail=%lld\n", cache, reason, (long long) detail);
        return {};
    };

    if (cont || shared || streams != 1 || ubatch.n_seqs_unq != 1 || ubatch.n_tokens == 0 || ubatch.is_pos_2d()) {
        return reject("expected non-contiguous allocation, one unified unshared stream, one sequence and 1D positions");
    }
    const auto seq = ubatch.seq_id_unq[0];
    if (seq < 0 || size_t(seq) >= seq_to_stream.size() || seq_to_stream[seq] != 0 ||
            (path.seq >= 0 && path.seq != seq)) {
        return reject("invalid sequence for binding", seq);
    }
    path.seq = seq;

    const auto & cells = all_cells[0];
    if (path.capacity != 0 && path.capacity != cells.size()) {
        return reject("base and full-size SWA capacities differ", cells.size());
    }
    if (path.capacity == 0) {
        if (path.page_size == 0 || path.count == 0 || path.count > cells.size()/path.page_size) {
            return reject("invalid path size");
        }
        const auto physical_pages = cells.size()/path.page_size;
        experiment_seen_pages.assign(physical_pages, false);
        for (unsigned i = 0; i < path.count; ++i) {
            const auto page = path.pages[i];
            if (page >= physical_pages || experiment_seen_pages[page]) {
                return reject("out of range or duplicate physical page", page);
            }
            experiment_seen_pages[page] = true;
        }
        path.capacity = cells.size();
    }

    const llama_pos start = ubatch.pos[0];
    if (start < 0 || uint64_t(start) + ubatch.n_tokens > uint64_t(path.count)*path.page_size) {
        return reject("positions exceed the bound path", start);
    }

    // A branch can read its trunk from rows owned exclusively by the other sequence.
    uint32_t borrowed = 0;
    for (uint32_t pos = 0; pos < uint32_t(start); ++pos) {
        const auto idx = path.row(pos);
        if (cells.is_empty(idx) || cells.pos_get(idx) != llama_pos(pos)) {
            return reject("missing or mismatched path prefix cell", idx);
        }
        borrowed += !cells.seq_has(idx, seq);
    }
    // An existing row owned by the selected sequence must never be silently dropped.
#ifdef CUSCO_EXPERIMENT_PAGED_READER
    const auto used_end = cells.size(); // Same diagnostic work span across reader layouts.
#else
    const auto used_end = cells.used_max_p1();
#endif
    for (uint32_t idx = 0; idx < used_end; ++idx) {
        if (!cells.is_empty(idx) && cells.seq_has(idx, seq)) {
            const auto pos = cells.pos_get(idx);
            if (pos >= start || !path.contains(pos, idx)) {
                return reject("existing selected-sequence cell is off path", idx);
            }
        }
    }

    llama_kv_cache::slot_info result{};
    result.resize(1); // s0, s1, and strm[0] are zero for the unified stream.
    auto & rows = result.idxs[0];
    rows.reserve(ubatch.n_tokens);
    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        const uint32_t pos = uint32_t(start) + i;
        if (ubatch.n_seq_id[i] != 1 || ubatch.seq_id[i][0] != seq || ubatch.pos[i] < 0 ||
                uint32_t(ubatch.pos[i]) != pos) {
            return reject("expected a consecutive single-sequence append", i);
        }
        const auto idx = path.row(pos);
        if (!cells.is_empty(idx)) {
            return reject("mapped write cell already occupied", idx);
        }
        rows.push_back(idx);
    }

    if (layers.empty()) {
        return reject("no K/V backing tensors");
    }
    size_t k_bytes = 0;
    size_t v_bytes = 0;
    for (const auto & layer : layers) {
        if (!experiment_gpu_tensor(layer.k) || !experiment_gpu_tensor(layer.v)) {
            return reject("K/V backing is not in a non-host GPU buffer", layer.il);
        }
        k_bytes += ggml_nbytes(layer.k);
        v_bytes += ggml_nbytes(layer.v);
    }
    LLAMA_LOG_INFO("cusco_path: cache=%s seq=%d prior=%u borrowed=%u writes=%u first_row=%u last_row=%u capacity=%u "
                   "gpu_k=%zu gpu_v=%zu gpu_k_bytes=%zu gpu_v_bytes=%zu\n",
            cache, seq, uint32_t(start), borrowed, ubatch.n_tokens, rows.front(), rows.back(), cells.size(),
            layers.size(), layers.size(), k_bytes, v_bytes);
    return result;
}

} // namespace

// The caller owns and must not mutate pages until the synchronous decode returns and
// this thread's binding is replaced or cleared. A null pointer leaves stock placement.
extern "C" LLAMA_API void cusco_experiment_path(const unsigned * pages, unsigned count, unsigned page_size) {
    experiment_path = {pages, count, page_size};
#ifdef CUSCO_EXPERIMENT_PAGED_READER
    if (!pages) cusco_reader_bind(nullptr, 0, 0, 0, 0);
#endif
}
