// Included by llama-context.cpp in the pinned overlay.
#include "cusco-paging.h"
#include "ggml-alloc.h"
#include "llama-kv-cache-iswa.h"

int llama_context::cusco_enable_paging(uint32_t page_rows) {
    if (cusco_paging || page_rows != llama_cusco_paging::page_rows ||
            model.arch != LLM_ARCH_GEMMA4 || model.devices.size() != 1 ||
            cparams.n_seq_max != 1 || !cparams.causal_attn || !cparams.flash_attn ||
            cparams.pipeline_parallel || model.hparams.f_max_alibi_bias != 0) {
        return -1;
    }
    auto * iswa = dynamic_cast<llama_kv_cache_iswa *>(memory.get());
    if (!iswa) {
        return -1;
    }
    const auto capacity = iswa->get_base()->get_size();
    if (capacity == 0 || capacity > uint32_t(INT32_MAX) || capacity % page_rows != 0 ||
            capacity != iswa->get_swa()->get_size()) {
        return -1;
    }
    const auto & hp = model.hparams;
    for (uint32_t il = 0; il < hp.n_layer(); ++il) {
        const auto d = hp.n_embd_head_k(il);
        const auto heads = hp.n_head_kv(il);
        if ((d != 256 && d != 512) || hp.n_embd_head_v(il) != d || !heads ||
                hp.n_head(il) % heads != 0 || (d == 512 && hp.n_head(il) / heads % 4 != 0) ||
                model.dev_layer(il) != model.devices[0].dev) {
            return -1;
        }
    }
    auto path = std::make_unique<llama_cusco_paging>();
    if (!iswa->get_base()->cusco_paging_collect(*path) || !iswa->get_swa()->cusco_paging_collect(*path) ||
            path->device != model.devices[0].dev) {
        return -1;
    }
    const auto reg = ggml_backend_dev_backend_reg(path->device);
    using supported_fn = bool (*)(ggml_backend_dev_t);
    const auto supported = reinterpret_cast<supported_fn>(
            ggml_backend_reg_get_proc_address(reg, "cusco_paging_supported"));
    path->copy_rows = reinterpret_cast<llama_cusco_paging::copy_rows_fn>(
            ggml_backend_reg_get_proc_address(reg, "cusco_paging_copy_rows"));
    if (!supported || !supported(path->device) || !path->copy_rows) {
        return -1;
    }
    path->seen.resize(capacity / page_rows);
    path->host_table.resize(1 + path->seen.size());
    path->meta.reset(ggml_init({ggml_tensor_overhead(), nullptr, true}));
    if (!path->meta) {
        return -1;
    }
    path->table = ggml_new_tensor_1d(path->meta.get(), GGML_TYPE_I32, path->host_table.size());
    ggml_set_name(path->table, "cusco_kv_page_table");
    path->buffer.reset(ggml_backend_alloc_ctx_tensors_from_buft(
            path->meta.get(), ggml_backend_dev_buffer_type(path->device)));
    if (!path->buffer) {
        return -1;
    }
    iswa->get_base()->cusco_paging = path.get();
    iswa->get_swa()->cusco_paging = path.get();
    cusco_paging = std::move(path);
    return 0;
}

LLAMA_API int cusco_paging_init(llama_context * ctx, uint32_t page_rows) try {
    return ctx ? ctx->cusco_enable_paging(page_rows) : -1;
} catch (...) {
    return -1;
}

LLAMA_API uint32_t cusco_paging_page_count(llama_context * ctx) {
    const auto * path = ctx ? ctx->cusco_get_paging() : nullptr;
    return path ? path->seen.size() : 0;
}

LLAMA_API uint64_t cusco_paging_page_bytes(llama_context * ctx) {
    const auto * path = ctx ? ctx->cusco_get_paging() : nullptr;
    return path ? path->page_bytes : 0;
}

LLAMA_API int cusco_paging_bind(llama_context * ctx, const uint32_t * pages, uint32_t page_count,
                              uint32_t prefix_rows, uint32_t append_rows) {
    auto * path = ctx ? ctx->cusco_get_paging() : nullptr;
    if (!path) {
        return -1;
    }
    path->ready = false;
    const uint64_t live = uint64_t(prefix_rows) + append_rows;
    constexpr uint32_t page = llama_cusco_paging::page_rows;
    if (!pages || append_rows == 0 || append_rows > ctx->n_ubatch() ||
            live > ctx->n_ctx_seq() || page_count > path->seen.size() ||
            page_count != (live + page - 1) / page) {
        return -1;
    }
    uint32_t checked = 0;
    while (checked < page_count && pages[checked] < path->seen.size() && !path->seen[pages[checked]]) {
        path->seen[pages[checked++]] = 1;
    }
    const bool valid = checked == page_count;
    while (checked) {
        path->seen[pages[--checked]] = 0;
    }
    if (!valid) {
        return -1;
    }

    // Decode may return with attention and output transfers still in flight.
    // Finish them before overwriting the context-owned device page table.
    // tensor_set itself completes the upload before the next graph is issued.
    ctx->synchronize();
    path->prefix = prefix_rows;
    path->append = append_rows;
    path->host_table[0] = live;
    std::memcpy(path->host_table.data() + 1, pages, page_count * sizeof(*pages));
    ggml_backend_tensor_set(path->table, path->host_table.data(), 0, (size_t(page_count) + 1) * sizeof(*pages));
    path->ready = true;
    return 0;
}

LLAMA_API int cusco_paging_copy(llama_context * ctx, uint32_t from_page, uint32_t to_page,
                               uint32_t live_rows, uint64_t * copied_bytes) {
    auto * path = ctx ? ctx->cusco_get_paging() : nullptr;
    constexpr uint32_t page = llama_cusco_paging::page_rows;
    if (!path || !copied_bytes || from_page == to_page || from_page >= path->seen.size() ||
            to_page >= path->seen.size() || live_rows == 0 || live_rows >= page) {
        return -1;
    }
    ctx->synchronize();
    path->copy_rows(path->device, path->backing.data(), path->backing.size(),
                    from_page * page, to_page * page, live_rows);
    *copied_bytes = path->page_bytes / page * live_rows;
    return 0;
}
