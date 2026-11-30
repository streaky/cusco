"""Generate private b10273 CUDA headers for the stock-arithmetic page reader."""
from pathlib import Path


def _replace(text, old, new, count=1):
    if text.count(old) != count:
        raise ValueError(f'unexpected pinned CUDA source: {old!r}')
    return text.replace(old, new)


def prepare_stock_reader(src: Path, work: Path) -> Path:
    vendor = src / 'ggml/src/ggml-cuda'
    out = work / 'stock-reader'
    out.mkdir()

    def source(name):
        return (vendor / f'fattn-{name}.cuh').read_text()

    def save(name, text):
        (out / f'fattn-{name}.cuh').write_text(text)

    # All modified definitions have TU-local linkage. Keep the stock launch
    # policy (including mask scan, occupancy, reduction and stream-K fixup).
    common = source('common')
    common = _replace(common, 'const int64_t nb33);', 'const int64_t nb33, cusco_page_map pages);')
    common = _replace(common, '\nvoid launch_fattn(', '\nstatic void launch_fattn(')
    common = _replace(common, 'mask ? mask->nb[3] : 0\n', 'mask ? mask->nb[3] : 0, cusco_stock_launch_pages\n')
    save('common', common)

    def kernel(name, end):
        text = source(name).split(end, 1)
        if len(text) != 2:
            raise ValueError(f'unexpected pinned CUDA header terminator: {end!r}')
        return _replace(text[0], 'const int64_t nb33) {', 'const int64_t nb33, cusco_page_map pages) {')

    def row_views(text, k_count, v_count, v_expr_count):
        for name, count in [('K', k_count), ('V', v_count)]:
            for spacing in [' ', '  ']:
                declaration = f'const half2{spacing}* const __restrict__ {name}_h2'
                occurrences = text.count(declaration)
                if occurrences:
                    text = _replace(text, declaration, f'const cusco_kv_rows {name}_h2', occurrences)
                    count -= occurrences
            if count:
                raise ValueError(f'unexpected pinned CUDA {name} row argument count')
        k_expr = '(const half2 *) (K + nb13*sequence + nb12*(head0 / gqa_ratio))'
        v_expr = '(const half2 *) (V + nb23*sequence + nb22*(head0 / gqa_ratio))'
        if v_expr_count == 2:
            k_expr = '(const half2  *) (K + nb13*sequence + nb12*z_KV)'
            v_expr = '(const half2 *) (V + nb23*sequence + nb22*z_KV)'
        import re
        for name in ['K', 'V']:
            text, count = re.subn(rf'const half2 +\* {name}_h2( += )', rf'const cusco_kv_rows {name}_h2\1', text)
            if count != v_expr_count:
                raise ValueError(f'unexpected pinned CUDA {name} row declaration count')
        text = _replace(text, k_expr, f'cusco_kv_rows{{{k_expr}, pages}}', v_expr_count)
        text = _replace(text, v_expr, f'cusco_kv_rows{{{v_expr}, pages}}', v_expr_count)
        return text

    tile = kernel('tile', '\nvoid ggml_cuda_flash_attn_ext_tile(')
    tile = _replace(tile, '\nvoid ggml_cuda_flash_attn_ext_tile_case(', '\nstatic void ggml_cuda_flash_attn_ext_tile_case(')
    tile = row_views(tile, 2, 1, 1)
    tile = _replace(tile, 'const half2 * const __restrict__ KV,', 'const cusco_kv_rows KV,', 2)
    tile = _replace(tile, 'KV + i*stride_KV + j', 'KV.row(i, stride_KV) + j', 2)
    tile = _replace(tile, 'K_h2 + int64_t(k_VKQ_0)*stride_K2 + k_KQ_0/2', 'K_h2.offset(k_VKQ_0, k_KQ_0/2)')
    tile = _replace(tile, 'V_h2 + int64_t(k_VKQ_0 + k0)*stride_V2', 'V_h2.offset(k_VKQ_0 + k0)')
    save('tile', tile)

    vec = kernel('vec', '\n#define DECL_FATTN_VEC_CASE(')
    vec = _replace(vec, '\nvoid ggml_cuda_flash_attn_ext_vec_case', '\nstatic void ggml_cuda_flash_attn_ext_vec_case', 2)
    vec = _replace(vec, '    K     += blockIdx.y*nthreads * nb11;\n    V     += blockIdx.y*nthreads * nb21;\n', '')
    vec = _replace(vec, 'K += gridDim.y*nthreads*nb11, V += gridDim.y*nthreads*nb21, ', '')
    vec = _replace(vec, 'K + i_KQ*nb11', 'K + size_t(pages.row(k_VKQ_0 + i_KQ))*nb11')
    vec = _replace(vec, 'V + k*nb21', 'V + size_t(pages.row(k_VKQ_0 + k))*nb21', 3)
    save('vec', vec)

    mma = kernel('mma-f16', '\n#define DECL_FATTN_MMA_F16_CASE(')
    mma = _replace(mma, '\nvoid ggml_cuda_flash_attn_ext_mma_f16_case(', '\nstatic void ggml_cuda_flash_attn_ext_mma_f16_case(')
    mma = row_views(mma, 2, 2, 2)
    mma = _replace(mma, 'const half2 * const __restrict__ KV,', 'const cusco_kv_rows KV,')
    mma = _replace(mma, 'KV + i*stride_KV + k*h2_per_chunk', 'KV.row(i, stride_KV) + k*h2_per_chunk', 2)
    for old, new in [
        ('V_h2 + int64_t(k_VKQ_0)*stride_V', 'V_h2.offset(k_VKQ_0)'),
        ('K_h2 + int64_t(k_VKQ_0)*stride_K + k0_start', 'K_h2.offset(k_VKQ_0, k0_start)'),
        ('K_h2 + int64_t(k_VKQ_0 + nbatch_fa)*stride_K', 'K_h2.offset(k_VKQ_0 + nbatch_fa)'),
        ('V_h2 + int64_t(k_VKQ_0)*stride_V + i0_start/2', 'V_h2.offset(k_VKQ_0, i0_start/2)'),
        ('K_h2 + int64_t(kb0)*nbatch_fa*stride_K', 'K_h2.offset(kb0*nbatch_fa)'),
    ][::-1]:
        mma = _replace(mma, old, new)
    save('mma-f16', mma)

    # Copy the actual pinned architecture/tensor selector, without the stock
    # public dispatch or its references to unrelated kernel instantiations.
    selector = (vendor / 'fattn.cu').read_text().split('// Best FlashAttention kernel for a specific GPU:', 1)[1]
    (out / 'fattn-selector.inc').write_text(selector.split('\nsize_t ggml_cuda_flash_attn_ext_get_alloc_size', 1)[0])
    return out
