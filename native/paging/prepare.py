#!/usr/bin/env python3
"""Materialize the Cusco paging backend over a clean pinned llama.cpp tree."""

import argparse
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True
from paged_cuda import before, generate, replace


PIN = 'a6aa6f5450eaad18b3c86631b5c3fff330f5a46e'  # b10273
HERE = Path(__file__).resolve().parent
CUDA = 'ggml/src/ggml-cuda'
# These prefixes in the two output directories belong to the overlay, including
# outputs from older runs that predate pruning.
GENERATED_PREFIXES = {
    'src': ('cusco-paging-', 'cusco-paging.'),
    CUDA: ('cusco-paged-', 'cusco-paged.', 'cusco-paging-', 'cusco-fattn-'),
}


def graph_cpp(text):
    for suffix, context, cache in (
            ('', 'llama_kv_cache_context', 'mctx'),
            ('_iswa', 'llama_kv_cache_iswa_context', 'mctx->get_base()')):
        reuse = f'''bool llm_graph_input_attn_kv{suffix}::can_reuse(const llm_graph_params & params) {{
    const auto * mctx = static_cast<const {context} *>(params.mctx);

    this->mctx = mctx;

    bool res = true;'''
        text = replace(text, reuse, reuse.replace('res = true', f'res = self_page_table == {cache}->cusco_get_page_table()'))
        build = f'    auto inp = std::make_unique<llm_graph_input_attn_kv{suffix}>(hparams, cparams, mctx_cur);'
        cache = cache.replace('mctx', 'mctx_cur', 1)
        text = replace(text, build, build + f'\n    inp->self_page_table = {cache}->cusco_get_page_table();')
    signature = '''                 int   il) const {
    const bool v_trans = v->nb[1] > v->nb[2];'''
    text = replace(text, signature, '''                 int   il,
         ggml_tensor * page_table,
         ggml_tensor * write_k,
         ggml_tensor * write_v) const {
    const bool v_trans = v->nb[1] > v->nb[2];
    GGML_ASSERT(!page_table || (cparams.flash_attn && !kq_b && !v_trans && !v_mla));''')
    text = replace(text, '        ggml_flash_attn_ext_add_sinks(cur, sinks);', '''        ggml_flash_attn_ext_add_sinks(cur, sinks);
        if (page_table) {
            // K and V are full-sized views. The page table and current
            // writes are real graph sources, not submission-thread state.
            cur->src[5] = page_table;
            cur->src[6] = write_k;
            cur->src[7] = write_v;
        }''')
    for suffix, store in (('', 'store to KV cache'), ('_iswa', 'optionally store to KV cache')):
        marker = f'ggml_tensor * llm_graph_context::build_attn(\n        llm_graph_input_attn_kv{suffix} * inp,'
        head = before(text, marker)
        tail = text[len(head):]
        end = tail.index('\nggml_tensor * llm_graph_context::build_attn(', len(marker))
        impl = tail[:end]
        impl = replace(impl, f'    // {store}\n', f'''    // {store}
    ggml_tensor * write_k = nullptr;
    ggml_tensor * write_v = nullptr;
''')
        for kv in 'kv':
            expression = f'mctx_cur->cpy_{kv}(ctx0, {kv}_cur, {kv}_idxs, il)'
            impl = replace(impl, f'        ggml_build_forward_expand(gf, {expression});',
                           f'        write_{kv} = {expression};\n        ggml_build_forward_expand(gf, write_{kv});')
        impl = replace(impl, '    ggml_tensor * q = q_cur;', '''    // An unsupported attention variant must not read a physical view.
    // The context rejects any such unreconciled cache read before compute.
    auto * page_table = cparams.flash_attn && !kq_b && !v_mla ? inp->self_page_table : nullptr;
    ggml_tensor * q = q_cur;''')
        for kv in 'kv':
            impl = replace(impl, f'mctx_cur->get_{kv}(ctx0, il)', f'mctx_cur->get_{kv}(ctx0, il, page_table != nullptr)')
        impl = replace(impl, 'build_attn_mha(q, k, v, kq_b, kq_mask, sinks, v_mla, kq_scale, il)',
                       'build_attn_mha(q, k, v, kq_b, kq_mask, sinks, v_mla, kq_scale, il,\n'
                       '            page_table, write_k, write_v)')
        text = head + impl + tail[end:]
    return text


def patched_files(src):
    files = {}

    def patch(rel, *changes):
        text = (src / rel).read_text()
        for old, new in changes:
            text = replace(text, old, new)
        files[rel] = text

    patch('src/llama-context.h',
          ('#pragma once', '#pragma once\n\n#include "cusco-paging-state.h"'),
          ('    llama_memory_t get_memory() const;', '''    llama_memory_t get_memory() const;
    cusco_paging_status cusco_enable_paging(uint32_t page_rows);
    llama_cusco_paging * cusco_get_paging() const { return cusco_paging.get(); }'''),
          ('    llama_memory_ptr memory;', '''    bool cusco_schedule_paging(ggml_cgraph * gf);

    llama_memory_ptr memory;
    std::unique_ptr<llama_cusco_paging> cusco_paging;'''))
    patch('src/llama-context.cpp',
          ('    if (model.hparams.no_alloc) {\n        for (size_t i = 0; i < backends.size(); ++i) {',
           '''    if (cusco_paging && cusco_paging->buffer) {
        auto * buffer = cusco_paging->buffer.get();
        ret[ggml_backend_buffer_get_type(buffer)].context += ggml_backend_buffer_get_size(buffer);
    }
    if (model.hparams.no_alloc) {
        for (size_t i = 0; i < backends.size(); ++i) {'''),
          ('int llama_context::decode(const llama_batch & batch_inp) {', '''int llama_context::decode(const llama_batch & batch_inp) {
    if (auto * path = cusco_paging.get()) {
        const bool ready = path->ready;
        path->ready = false;
        if (!ready || !cparams.causal_attn || !cparams.flash_attn ||
                !batch_inp.token || batch_inp.embd || !batch_inp.pos ||
                batch_inp.n_tokens != static_cast<int32_t>(path->append)) {
            return -1;
        }
        for (uint32_t i = 0; i < path->append; ++i) {
            if (batch_inp.pos[i] != static_cast<llama_pos>(path->prefix + i) ||
                    (batch_inp.n_seq_id && batch_inp.n_seq_id[i] != 1) ||
                    (batch_inp.seq_id && (!batch_inp.seq_id[i] || batch_inp.seq_id[i][0] != 0))) {
                return -1;
            }
        }
    }
'''),
          ('        if (!ggml_backend_sched_alloc_graph(sched.get(), gf)) {', '''        if (cusco_paging && !cusco_schedule_paging(gf)) {
            LLAMA_LOG_ERROR("%s: graph cannot use resident KV paging\\n", __func__);
            res->reset();
            ret = GGML_STATUS_FAILED;
            return nullptr;
        }

        if (!ggml_backend_sched_alloc_graph(sched.get(), gf)) {'''),
          ('''    this->n_outputs = save_n_outputs;

    // initialize scheduler with the specified graph''', '''    this->n_outputs = save_n_outputs;

    if (cusco_paging && (!gf || !cusco_schedule_paging(gf))) {
        if (cusco_paging->validating && gf) {
            throw llama_cusco_paging::unsupported_graph{};
        }
        LLAMA_LOG_ERROR("%s: reserve graph cannot use resident KV paging\\n", __func__);
        res->reset();
        return nullptr;
    }

    // initialize scheduler with the specified graph'''))
    files['src/llama-context.cpp'] += '\n#include "cusco-paging-context.inc"\n'
    patch('src/llama-kv-cache.h',
          ('#pragma once', '#pragma once\n\n#include "cusco-paging-state.h"'),
          ('private:\n    const llama_model & model;', '''private:
    friend struct llama_context;
    friend class llama_kv_cache_context;
    llama_cusco_paging * cusco_paging = nullptr;
    bool cusco_paging_collect(llama_cusco_paging & path) const;
    bool cusco_paging_supports(bool (*supported)(ggml_backend_dev_t, uint32_t, uint32_t, uint32_t, float),
                               ggml_backend_dev_t dev) const;
    slot_info_vec_t cusco_paging_prepare(const std::vector<llama_ubatch> & ubatches) const;
    void cusco_paging_mask(ggml_tensor * dst, const llama_ubatch & ubatch) const;

    const llama_model & model;'''),
          ('    uint32_t get_n_kv() const;', '''    uint32_t get_n_kv() const;
    ggml_tensor * cusco_get_page_table() const {
        return kv->cusco_paging ? kv->cusco_paging->table : nullptr;
    }'''),
          *((f'    ggml_tensor * get_{kv}(ggml_context * ctx, int32_t il) const;',
             f'    ggml_tensor * get_{kv}(ggml_context * ctx, int32_t il, bool physical = false) const;')
            for kv in 'kv'))
    patch('src/llama-kv-cache.cpp',
          ('static bool ggml_is_power_of_2', '#include "cusco-paging-cache.inc"\n\nstatic bool ggml_is_power_of_2'),
          ('llama_kv_cache::slot_info_vec_t llama_kv_cache::prepare(const std::vector<llama_ubatch> & ubatches) {',
           '''llama_kv_cache::slot_info_vec_t llama_kv_cache::prepare(const std::vector<llama_ubatch> & ubatches) {
    if (cusco_paging) {
        return cusco_paging_prepare(ubatches);
    }
'''),
          ('uint32_t llama_kv_cache::get_n_kv(const slot_info & sinfo) const {',
           '''uint32_t llama_kv_cache::get_n_kv(const slot_info & sinfo) const {
    if (cusco_paging) {
        return GGML_PAD(std::max(1u, cusco_paging->live()), 256u);
    }
'''),
          ('void llama_kv_cache::set_input_kq_mask(ggml_tensor * dst, const llama_ubatch * ubatch, bool causal_attn) const {',
           '''void llama_kv_cache::set_input_kq_mask(ggml_tensor * dst, const llama_ubatch * ubatch, bool causal_attn) const {
    if (cusco_paging) {
        GGML_ASSERT(causal_attn);
        cusco_paging_mask(dst, *ubatch);
        return;
    }
'''),
          ('    kv->apply_ubatch(sinfos[i_cur], ubatches[i_cur]);', '''    if (!kv->cusco_paging) {
        kv->apply_ubatch(sinfos[i_cur], ubatches[i_cur]);
    }'''),
          *((f'llama_kv_cache_context::get_{kv}(ggml_context * ctx, int32_t il) const {{\n'
             f'    return kv->get_{kv}(ctx, il, n_kv, sinfos[i_cur]);',
             f'llama_kv_cache_context::get_{kv}(ggml_context * ctx, int32_t il, bool physical) const {{\n'
             f'    return kv->get_{kv}(ctx, il, physical ? kv->get_size() : n_kv, sinfos[i_cur]);')
            for kv in 'kv'))
    patch('src/llama-graph.h',
          *((f'class llm_graph_input_attn_kv{suffix} : public llm_graph_input_i {{\npublic:',
             f'class llm_graph_input_attn_kv{suffix} : public llm_graph_input_i {{\npublic:\n'
             '    ggml_tensor * self_page_table = nullptr;')
            for suffix in ('', '_iswa')),
          ('''                  float   kq_scale,
                    int   il) const;

    llm_graph_input_attn_no_cache''', '''                  float   kq_scale,
                    int   il,
            ggml_tensor * page_table = nullptr,
            ggml_tensor * write_k = nullptr,
            ggml_tensor * write_v = nullptr) const;

    llm_graph_input_attn_no_cache'''))
    files['src/llama-graph.cpp'] = graph_cpp((src / 'src/llama-graph.cpp').read_text())

    patch(f'{CUDA}/fattn.cu',
          ('void ggml_cuda_flash_attn_ext(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {\n    ggml_cuda_set_device(ctx.device);',
           '''#if defined(FLASH_ATTN_AVAILABLE) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
void cusco_paged_attention(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
#endif

void ggml_cuda_flash_attn_ext(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_set_device(ctx.device);
#if defined(FLASH_ATTN_AVAILABLE) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (dst->src[5]) {
        cusco_paged_attention(ctx, dst);
        return;
    }
#endif'''))
    patch(f'{CUDA}/ggml-cuda.cu',
          ('static bool ggml_backend_cuda_device_supports_op(ggml_backend_dev_t dev, const ggml_tensor * op) {',
           '''#include "cusco-paging-backend.inc"

static bool ggml_backend_cuda_device_supports_op(ggml_backend_dev_t dev, const ggml_tensor * op) {'''),
          ('            return ggml_cuda_flash_attn_ext_supported(dev_ctx->device, op);',
           '''            return op->src[5] ? cusco_paging_supports_op(dev_ctx->device, op) :
                ggml_cuda_flash_attn_ext_supported(dev_ctx->device, op);'''),
          ('static void * ggml_backend_cuda_reg_get_proc_address(ggml_backend_reg_t reg, const char * name) {',
           '''static void * ggml_backend_cuda_reg_get_proc_address(ggml_backend_reg_t reg, const char * name) {
    if (strcmp(name, "cusco_paging_supported") == 0) {
        return (void *)cusco_paging_supported;
    }'''))
    patch('ggml/src/ggml-cpu/ggml-cpu.cpp',
          ('static bool ggml_backend_cpu_device_supports_op(ggml_backend_dev_t dev, const struct ggml_tensor * op) {',
           '''static bool ggml_backend_cpu_device_supports_op(ggml_backend_dev_t dev, const struct ggml_tensor * op) {
    if (op->op == GGML_OP_FLASH_ATTN_EXT && op->src[5]) {
        return false;
    }'''))
    files.update({f'{CUDA}/{name}': text for name, text in generate(src / CUDA).items()})
    for name in ('cusco-paging.h', 'cusco-paging-state.h', 'cusco-paging-cache.inc', 'cusco-paging-context.inc'):
        files[f'src/{name}'] = (HERE / name).read_text()
    for name in ('cusco-paged.cu', 'cusco-paged-kernels.cuh', 'cusco-paging-backend.inc'):
        files[f'{CUDA}/{name}'] = (HERE / name).read_text()
    return files


def put(root, name, data, mode):
    dest = root / name
    # Check before mkdir, which otherwise could follow an existing symlink.
    if dest.parent.resolve() != dest.parent or dest.is_symlink():
        raise ValueError(f'refusing a symlink in the overlay: {dest}')
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and stat.S_IMODE(dest.stat().st_mode) == mode and dest.read_bytes() == data:
        return
    fd, temp = tempfile.mkstemp(dir=dest.parent)
    try:
        with os.fdopen(fd, 'wb') as output:
            output.write(data)
            os.fchmod(output.fileno(), mode)
        os.replace(temp, dest)
    finally:
        Path(temp).unlink(missing_ok=True)


def generated_path(name):
    directory, _, leaf = name.rpartition('/')
    return leaf.startswith(GENERATED_PREFIXES.get(directory, ()))


def prune_generated(root, current):
    stale = []
    for directory in GENERATED_PREFIXES:
        parent = root / directory
        if parent.resolve() != parent:
            raise ValueError(f'refusing a symlink in the overlay: {parent}')
        if not parent.exists():
            continue
        for dest in parent.iterdir():
            name = dest.relative_to(root).as_posix()
            if name in current or not generated_path(name):
                continue
            if not stat.S_ISREG(dest.lstat().st_mode):
                raise ValueError(f'refusing a nonregular stale overlay path: {dest}')
            stale.append(dest)
    for dest in stale:
        dest.unlink()


def prepare(source, overlay):
    source = source.resolve(strict=True)
    if overlay.is_symlink():
        raise ValueError('the overlay directory cannot be a symlink')
    overlay = overlay.resolve()
    if source == overlay or source in overlay.parents or overlay in source.parents:
        raise ValueError('the overlay and pinned checkout must be separate trees')

    def git(*args):
        return subprocess.check_output(('git', '-C', source, *args),
                                       env={**os.environ, 'GIT_OPTIONAL_LOCKS': '0'})

    if git('rev-parse', 'HEAD').decode().strip() != PIN or git('status', '--porcelain', '--untracked-files=no'):
        raise ValueError('requires the clean b10273 llama.cpp checkout')
    files = patched_files(source)
    entries = git('ls-tree', '-rz', PIN).split(b'\0')[:-1]
    tracked = set()
    for entry in entries:
        meta, raw_name = entry.split(b'\t', 1)
        git_mode, kind, _ = meta.split()
        name = os.fsdecode(raw_name)
        if kind != b'blob' or git_mode not in (b'100644', b'100755'):
            raise ValueError(f'unexpected nonregular tracked path in b10273: {name}')
        tracked.add(name)
        text = files.pop(name, None)
        data = (source / name).read_bytes() if text is None else text.encode()
        put(overlay, name, data, 0o755 if git_mode == b'100755' else 0o644)
    for name, text in files.items():
        if not generated_path(name):
            raise ValueError(f'generated file outside the overlay namespace: {name}')
        put(overlay, name, text.encode(), 0o644)
    prune_generated(overlay, tracked | files.keys())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('overlay', type=Path)
    args = parser.parse_args()
    try:
        prepare(args.source, args.overlay)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))
