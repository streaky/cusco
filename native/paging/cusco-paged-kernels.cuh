#pragma once

#include "common.cuh"

#if defined(FLASH_ATTN_AVAILABLE) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include "convert.cuh"
#include "mma.cuh"
#include "vecdotq.cuh"

#include <cstdint>

namespace cusco_paged {

struct cusco_page_map {
    const uint32_t * table;

    __device__ __forceinline__ uint32_t row(uint32_t logical) const {
        // Masked padding has no physical reservation. Read a valid row so the
        // stock multiply and softmax never consume unallocated or stale values.
        logical = logical < table[0] ? logical : 0;
        const auto * entries = table + 2;
        return table[1] ? entries[logical] : (entries[logical >> 6] << 6) | (logical & 63u);
    }
};

struct cusco_kv_rows {
    const half2 * base;
    cusco_page_map map;
    uint32_t first = 0;

    __device__ __forceinline__ cusco_kv_rows offset(uint32_t rows, uint32_t columns = 0) const {
        return {base + columns, map, first + rows};
    }

    __device__ __forceinline__ const half2 * row(uint32_t i, uint32_t stride) const {
        return base + size_t(map.row(first + i)) * stride;
    }
};

} // namespace cusco_paged
#endif
