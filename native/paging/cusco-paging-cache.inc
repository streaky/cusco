// Included by llama-kv-cache.cpp in the pinned overlay.
bool llama_kv_cache::cusco_paging_collect(llama_cusco_paging & path) const {
    if (v_trans || n_stream != 1 || n_seq_max != 1 || other || v_cells[0].used_max_p1() != 0 ||
            (swa_type != LLAMA_SWA_TYPE_NONE && swa_type != LLAMA_SWA_TYPE_STANDARD)) {
        return false;
    }
    for (const auto & layer : layers) {
        for (const auto * t : {layer.k, layer.v}) {
            if (!t || !t->buffer || t->type != GGML_TYPE_F16 || !ggml_is_contiguous(t) ||
                    t->ne[1] != get_size() || t->ne[2] != 1 || t->ne[3] != 1) {
                return false;
            }
            const auto buft = ggml_backend_buffer_get_type(t->buffer);
            const auto dev = ggml_backend_buft_get_device(buft);
            if (!dev || buft != ggml_backend_dev_buffer_type(dev) ||
                    (path.device && path.device != dev)) {
                return false;
            }
            path.device = dev;
            // Count shared layer storage exactly once, even if a model aliases tensors.
            if (path.backing.insert(t).second) {
                path.page_bytes += t->nb[1] * llama_cusco_paging::page_rows;
            }
        }
    }
    return true;
}

bool llama_kv_cache::cusco_paging_supports(
        bool (*supported)(ggml_backend_dev_t, uint32_t, uint32_t, uint32_t, float),
        ggml_backend_dev_t dev) const {
    const float softcap = hparams.attn_soft_cap ? hparams.f_attn_logit_softcapping : 0.0f;
    // Check model-layer shapes, not just backing layers: a layer may
    // reuse another layer's cache, but still have its own query width.
    for (const auto & entry : map_layer_ids) {
        const auto il = entry.first;
        const auto & layer = layers[entry.second];
        const auto heads = hparams.n_head(il);
        const auto heads_kv = hparams.n_head_kv(il);
        if (!heads || !heads_kv || heads % heads_kv != 0 ||
                layer.k->ne[0] != hparams.n_embd_k_gqa(il) ||
                layer.v->ne[0] != hparams.n_embd_v_gqa(il) ||
                !supported(dev, hparams.n_embd_head_k(il), hparams.n_embd_head_v(il),
                           heads / heads_kv, softcap)) {
            return false;
        }
    }
    return true;
}

llama_kv_cache::slot_info_vec_t llama_kv_cache::cusco_paging_prepare(const std::vector<llama_ubatch> & ubatches) const {
    if (ubatches.size() != 1 || ubatches.front().n_tokens != cusco_paging->append ||
            ubatches.front().n_seqs_unq != 1 || ubatches.front().seq_id_unq[0] != 0) {
        return {};
    }
    const auto & ubatch = ubatches.front();
    slot_info_vec_t slots(1);
    auto & slot = slots.front();
    slot.s0 = slot.s1 = 0;
    slot.resize(1);
    slot.strm[0] = 0;
    slot.idxs[0].reserve(ubatch.n_tokens);
    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        const uint32_t pos = cusco_paging->prefix + i;
        if (ubatch.pos[i] != static_cast<llama_pos>(pos)) {
            return {};
        }
        slot.idxs[0].push_back(cusco_paging->row(pos));
    }
    return slots;
}

void llama_kv_cache::cusco_paging_mask(ggml_tensor * dst, const llama_ubatch & ubatch) const {
    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));
    GGML_ASSERT(dst->ne[1] == ubatch.n_tokens && dst->ne[2] == 1 && dst->ne[3] == 1);
    const auto n = static_cast<uint32_t>(dst->ne[0]);
    const auto fill = [&](auto * data, auto drop) {
        for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
            const auto pos = ubatch.pos[i];
            auto * row = data + size_t(i) * n;
            uint32_t first = 0;
            // Match stock standard SWA semantics in logical position space.
            if (swa_type == LLAMA_SWA_TYPE_STANDARD) {
                first = pos + 1 > n_swa ? pos + 1 - n_swa : 0;
            }
            std::fill(row, row + first, drop);
            std::fill(row + first, row + pos + 1, 0);
            std::fill(row + pos + 1, row + n, drop);
        }
    };
    if (dst->type == GGML_TYPE_F16) {
        fill(static_cast<ggml_fp16_t *>(dst->data), ggml_fp32_to_fp16(-INFINITY));
    } else {
        GGML_ASSERT(dst->type == GGML_TYPE_F32);
        fill(static_cast<float *>(dst->data), -INFINITY);
    }
}
