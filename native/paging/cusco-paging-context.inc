// Included by llama-context.cpp in the pinned overlay.
#include "cusco-paging.h"
#include "ggml-alloc.h"
#include "llama-kv-cache-iswa.h"

#include <algorithm>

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
    if (!supported || !supported(path->device)) {
        return -1;
    }
    path->seen.resize(capacity / page_rows);
    path->segments.resize(path->seen.size());
    path->host_table.resize(size_t(capacity) + llama_cusco_paging::table_header);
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

LLAMA_API int cusco_paging_bind(llama_context * ctx, const cusco_page_segment * segments, uint32_t page_count,
                              uint32_t prefix_rows, uint32_t append_rows) {
    auto * path = ctx ? ctx->cusco_get_paging() : nullptr;
    if (!path) {
        return -1;
    }
    path->ready = false;
    const uint64_t total = uint64_t(prefix_rows) + append_rows;
    constexpr uint32_t page = llama_cusco_paging::page_rows;
    constexpr uint32_t header = llama_cusco_paging::table_header;
    if (!segments || !page_count || append_rows == 0 || append_rows > ctx->n_ubatch() ||
            total > ctx->n_ctx_seq() || total > path->host_table.size() - header ||
            page_count > path->seen.size() || segments[0].start != 0) {
        return -1;
    }
    const uint32_t live = static_cast<uint32_t>(total);
    uint32_t checked = 0;
    uint32_t common = 0;
    bool direct = false;
    for (; checked < page_count; ++checked) {
        const auto & segment = segments[checked];
        const auto end = checked + 1 < page_count ? segments[checked + 1].start : live;
        if (segment.page >= path->seen.size() || path->seen[segment.page] ||
                end > live || end <= segment.start || end - segment.start > page) {
            break;
        }
        path->seen[segment.page] = 1;
        direct |= segment.start != checked * page;
        if (common == checked && common < path->segment_count &&
                segment.start == path->segments[common].start && segment.page == path->segments[common].page) {
            ++common;
        }
    }
    const bool valid = checked == page_count;
    while (checked) {
        path->seen[segments[--checked].page] = 0;
    }
    if (!valid) {
        return -1;
    }

    uint32_t unchanged = 0;
    if (direct && path->host_table[1]) {
        // An unchanged segment can gain or lose rows at its end when the
        // next segment starts at a different position, or the path ends.
        const auto old_end = common < path->segment_count ? path->segments[common].start : path->live();
        const auto new_end = common < page_count ? segments[common].start : live;
        unchanged = std::min(old_end, new_end);
    }

    // Decode may return with attention and output transfers still in flight.
    // Finish them before overwriting the context-owned device page table.
    // tensor_set itself completes the upload before the next graph is issued.
    ctx->synchronize();
    path->prefix = prefix_rows;
    path->append = append_rows;
    path->host_table[0] = live;
    path->host_table[1] = direct;
    auto * entries = path->host_table.data() + header;
    const auto upload = [&](size_t first, size_t end) {
        ggml_backend_tensor_set(path->table, path->host_table.data() + first,
                                first * sizeof(uint32_t), (end - first) * sizeof(uint32_t));
    };
    if (direct) {
        // Start at the last matching segment: it may have grown even if
        // its descriptor (start and page) was unchanged.
        for (uint32_t i = common && unchanged ? common - 1 : 0; i < page_count; ++i) {
            const auto & segment = segments[i];
            const auto end = i + 1 < page_count ? segments[i + 1].start : live;
            for (uint32_t row = std::max(segment.start, unchanged); row < end; ++row) {
                entries[row] = segment.page * page + (row - segment.start);
            }
        }
        if (unchanged == 0) {
            upload(0, size_t(header) + live);
        } else {
            upload(0, header);
            if (unchanged < live) {
                upload(size_t(header) + unchanged, size_t(header) + live);
            }
        }
    } else {
        for (uint32_t i = 0; i < page_count; ++i) {
            entries[i] = segments[i].page;
        }
        upload(0, size_t(header) + page_count);
    }
    std::copy(segments + common, segments + page_count, path->segments.begin() + common);
    path->segment_count = page_count;
    path->ready = true;
    return 0;
}
