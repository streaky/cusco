// Included by llama-context.cpp in the pinned overlay.
#include "cusco-paging.h"
#include "ggml-alloc.h"
#include "llama-kv-cache-iswa.h"

#include <algorithm>
#include <new>

cusco_paging_status llama_context::cusco_enable_paging(uint32_t page_rows) {
    if (cusco_paging || page_rows != llama_cusco_paging::page_rows || model.devices.size() != 1 ||
            llama_model_has_encoder(&model) || model.hparams.n_pos_per_embd() != 1 ||
            cparams.n_seq_max != 1 || !cparams.causal_attn || !cparams.flash_attn ||
            cparams.pipeline_parallel || model.hparams.f_max_alibi_bias != 0) {
        return CUSCO_PAGING_INCOMPATIBLE;
    }
    auto * iswa = dynamic_cast<llama_kv_cache_iswa *>(memory.get());
    auto * base = iswa ? iswa->get_base() : dynamic_cast<llama_kv_cache *>(memory.get());
    auto * swa = iswa ? iswa->get_swa() : nullptr;
    if (!base) {
        return CUSCO_PAGING_INCOMPATIBLE;
    }
    const auto capacity = base->get_size();
    // CUDA attention consumes a logical mask padded to its 256-row tile.
    // Full-size SWA and full attention share the same physical row IDs.
    if (capacity == 0 || capacity > uint32_t(INT32_MAX) || capacity % 256 != 0 ||
            (swa && capacity != swa->get_size())) {
        return CUSCO_PAGING_INCOMPATIBLE;
    }
    auto path = std::make_unique<llama_cusco_paging>();
    if (!base->cusco_paging_collect(*path) || (swa && !swa->cusco_paging_collect(*path)) ||
            !path->device || path->device != model.devices[0].dev) {
        return CUSCO_PAGING_INCOMPATIBLE;
    }
    for (const auto & backend : backends) {
        if (ggml_backend_get_device(backend.get()) == path->device) {
            path->backend = backend.get();
            break;
        }
    }
    if (!path->backend) {
        return CUSCO_PAGING_BACKEND;
    }
    const auto reg = ggml_backend_dev_backend_reg(path->device);
    using supported_fn = bool (*)(ggml_backend_dev_t, uint32_t, uint32_t, uint32_t, float);
    const auto supported = reinterpret_cast<supported_fn>(
            ggml_backend_reg_get_proc_address(reg, "cusco_paging_supported"));
    if (!supported || !base->cusco_paging_supports(supported, path->device) ||
            (swa && !swa->cusco_paging_supports(supported, path->device))) {
        return CUSCO_PAGING_INCOMPATIBLE;
    }
    path->seen.resize(capacity / page_rows);
    path->segments.resize(path->seen.size());
    path->host_table.resize(size_t(capacity) + llama_cusco_paging::table_header);
    path->meta.reset(ggml_init({ggml_tensor_overhead(), nullptr, true}));
    if (!path->meta) {
        return CUSCO_PAGING_NOMEM;
    }
    path->table = ggml_new_tensor_1d(path->meta.get(), GGML_TYPE_I32, path->host_table.size());
    ggml_set_name(path->table, "cusco_kv_page_table");
    path->buffer.reset(ggml_backend_alloc_ctx_tensors_from_buft(
            path->meta.get(), ggml_backend_dev_buffer_type(path->device)));
    if (!path->buffer) {
        return CUSCO_PAGING_NOMEM;
    }
    base->cusco_paging = path.get();
    if (swa) {
        swa->cusco_paging = path.get();
    }
    cusco_paging = std::move(path);
    // The initial scheduler reservation used ordinary KV operations. Rebuild
    // the token-generation and worst-case prompt graphs with paging attached
    // and audit their actual operators, layout, and backend before publishing.
    cusco_paging->validating = true;
    sched_need_reserve = true;
    sched_reserve();
    cusco_paging->validating = false;
    return CUSCO_PAGING_OK;
}

bool llama_context::cusco_schedule_paging(ggml_cgraph * gf) {
    const auto & path = *cusco_paging;
    bool paged = false;
    const auto is_backing = [&](const ggml_tensor * src) {
        return src && path.backing.count(src->view_src ? src->view_src : src);
    };
    // Audit actual backing-storage consumers, including alternate attention
    // builders. Paged row IDs are never valid for an ordinary cache read.
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        auto * node = ggml_graph_node(gf, i);
        if (node->op == GGML_OP_VIEW || node->op == GGML_OP_RESHAPE ||
                node->op == GGML_OP_PERMUTE || node->op == GGML_OP_TRANSPOSE) {
            continue;
        }
        const bool read = node->op == GGML_OP_FLASH_ATTN_EXT && node->src[5] == path.table;
        if (read && (!is_backing(node->src[1]) || !is_backing(node->src[2]))) {
            return false;
        }
        bool write = false;
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            const auto * src = node->src[j];
            if (!is_backing(src)) {
                continue;
            }
            if (node->op == GGML_OP_SET_ROWS && j == 2) {
                write = true;
            } else if (!(read && (j == 1 || j == 2 ||
                    ((j == 6 || j == 7) && src->op == GGML_OP_SET_ROWS)))) {
                return false;
            }
        }
        if (read || write) {
            if (!ggml_backend_dev_supports_op(path.device, node)) {
                return false;
            }
            ggml_backend_sched_set_tensor_backend(sched.get(), node, path.backend);
        }
        paged |= read;
    }
    return paged;
}

LLAMA_API cusco_paging_status cusco_paging_init(llama_context * ctx, uint32_t page_rows) try {
    return ctx ? ctx->cusco_enable_paging(page_rows) : CUSCO_PAGING_INCOMPATIBLE;
} catch (const llama_cusco_paging::unsupported_graph &) {
    return CUSCO_PAGING_INCOMPATIBLE;
} catch (const std::bad_alloc &) {
    return CUSCO_PAGING_NOMEM;
} catch (...) {
    return CUSCO_PAGING_BACKEND;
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
