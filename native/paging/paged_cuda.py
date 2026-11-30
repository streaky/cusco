"""Generate the page-addressed version of b10273's stock CUDA attention."""

import re


def replace(text, old, new, count=1):
    if text.count(old) != count:
        raise ValueError(f'unexpected b10273 source (wanted {count} occurrences): {old!r}')
    return text.replace(old, new)


def before(text, marker):
    return replace(text, marker, marker).split(marker, 1)[0]


def generate(root):
    def source(name):
        return (root / f'fattn-{name}.cuh').read_text()

    def kernel(name, marker):
        text = before(source(name), marker)
        text = replace(text, '#include "fattn-common.cuh"', '#include "cusco-fattn-common.cuh"')
        return replace(text, 'const int64_t nb33) {', 'const int64_t nb33, cusco_page_map pages) {')

    # K and V are full backing tensors in the graph. The logical padded extent
    # is the mask width, not the physical row count; the stock arithmetic and
    # launch planner still operate over that logical extent.
    common = source('common')
    common = replace(common, 'const int64_t nb33);', 'const int64_t nb33, cusco_page_map pages);')
    common = replace(common, '    const ggml_tensor * sinks = dst->src[4];',
                     '    const ggml_tensor * sinks = dst->src[4];\n'
                     '    const int64_t logical_n_kv = mask->ne[0];\n'
                     '    const cusco_page_map pages{static_cast<const uint32_t *>(dst->src[5]->data)};')
    for old in ['K->ne[1] % FATTN_KQ_STRIDE', 'K->ne[1] / FATTN_KQ_STRIDE',
                'K->ne[1] + nbatch_fa', 'K->ne[0], K->ne[1], K->ne[2], K->ne[3], nb11']:
        common = replace(common, old, old.replace('K->ne[1]', 'logical_n_kv'))
    common = replace(common, 'mask ? mask->nb[3] : 0\n', 'mask ? mask->nb[3] : 0, pages\n')

    def row_views(text, k_count, v_count, mma=False):
        for name, remaining in [('K', k_count), ('V', v_count)]:
            for spacing in [' ', '  ']:
                declaration = f'const half2{spacing}* const __restrict__ {name}_h2'
                occurrences = text.count(declaration)
                if occurrences:
                    text = replace(text, declaration, f'const cusco_kv_rows {name}_h2', occurrences)
                    remaining -= occurrences
            if remaining:
                raise ValueError(f'unexpected b10273 CUDA {name} row argument count')
        expressions = [('K', '(const half2  *) (K + nb13*sequence + nb12*z_KV)' if mma else
                             '(const half2 *) (K + nb13*sequence + nb12*(head0 / gqa_ratio))'),
                       ('V', '(const half2 *) (V + nb23*sequence + nb22*z_KV)' if mma else
                             '(const half2 *) (V + nb23*sequence + nb22*(head0 / gqa_ratio))')]
        for name, expr in expressions:
            text, count = re.subn(rf'const half2 +\* {name}_h2( += )', rf'const cusco_kv_rows {name}_h2\1', text)
            if count != (2 if mma else 1):
                raise ValueError(f'unexpected b10273 CUDA {name} row declaration count')
            text = replace(text, expr, f'cusco_kv_rows{{{expr}, pages}}', count)
        return text

    tile = kernel('tile', '\nvoid ggml_cuda_flash_attn_ext_tile(')
    tile = row_views(tile, 2, 1)
    tile = replace(tile, 'const half2 * const __restrict__ KV,', 'const cusco_kv_rows KV,', 2)
    tile = replace(tile, 'KV + i*stride_KV + j', 'KV.row(i, stride_KV) + j', 2)
    tile = replace(tile, 'K_h2 + int64_t(k_VKQ_0)*stride_K2 + k_KQ_0/2', 'K_h2.offset(k_VKQ_0, k_KQ_0/2)')
    tile = replace(tile, 'V_h2 + int64_t(k_VKQ_0 + k0)*stride_V2', 'V_h2.offset(k_VKQ_0 + k0)')
    tile = replace(tile, 'K->ne[1] % FATTN_KQ_STRIDE', 'mask->ne[0] % FATTN_KQ_STRIDE')

    vec = kernel('vec', '\n#define DECL_FATTN_VEC_CASE(')
    vec = replace(vec, '    K     += blockIdx.y*nthreads * nb11;\n    V     += blockIdx.y*nthreads * nb21;\n', '')
    vec = replace(vec, 'K += gridDim.y*nthreads*nb11, V += gridDim.y*nthreads*nb21, ', '')
    vec = replace(vec, 'K + i_KQ*nb11', 'K + size_t(pages.row(k_VKQ_0 + i_KQ))*nb11')
    vec = replace(vec, 'V + k*nb21', 'V + size_t(pages.row(k_VKQ_0 + k))*nb21', 3)

    mma = kernel('mma-f16', '\n#define DECL_FATTN_MMA_F16_CASE(')
    mma = row_views(mma, 2, 2, mma=True)
    mma = replace(mma, 'const half2 * const __restrict__ KV,', 'const cusco_kv_rows KV,')
    mma = replace(mma, 'KV + i*stride_KV + k*h2_per_chunk', 'KV.row(i, stride_KV) + k*h2_per_chunk', 2)
    for old, new in [
        ('V_h2 + int64_t(k_VKQ_0)*stride_V + i0_start/2', 'V_h2.offset(k_VKQ_0, i0_start/2)'),
        ('V_h2 + int64_t(k_VKQ_0)*stride_V', 'V_h2.offset(k_VKQ_0)'),
        ('K_h2 + int64_t(k_VKQ_0)*stride_K + k0_start', 'K_h2.offset(k_VKQ_0, k0_start)'),
        ('K_h2 + int64_t(k_VKQ_0 + nbatch_fa)*stride_K', 'K_h2.offset(k_VKQ_0 + nbatch_fa)'),
        ('K_h2 + int64_t(kb0)*nbatch_fa*stride_K', 'K_h2.offset(kb0*nbatch_fa)'),
    ]:
        mma = replace(mma, old, new)

    selector = (root / 'fattn.cu').read_text().split('// Best FlashAttention kernel for a specific GPU:', 1)[1]
    selector = before(selector, '\nsize_t ggml_cuda_flash_attn_ext_get_alloc_size')
    selector = replace(selector, 'K->ne[1]', 'mask->ne[0]', 3)
    return {
        'cusco-fattn-common.cuh': common,
        'cusco-fattn-mma-f16.cuh': mma,
        'cusco-fattn-tile.cuh': tile,
        'cusco-fattn-vec.cuh': vec,
        'cusco-fattn-selector.inc': selector,
    }
