#pragma once

#include "ggml-cpp.h"

#include <cstdint>
#include <vector>

struct llama_cusco_paging {
    static constexpr uint32_t page_rows = 64;
    using copy_rows_fn = void (*)(ggml_backend_dev_t, const ggml_tensor * const *, size_t,
                                  uint32_t, uint32_t, uint32_t);

    ggml_context_ptr meta;
    ggml_backend_buffer_ptr buffer;
    ggml_tensor * table = nullptr;
    ggml_backend_dev_t device = nullptr;
    copy_rows_fn copy_rows = nullptr;
    std::vector<const ggml_tensor *> backing;
    uint64_t page_bytes = 0;

    // Upload layout: live row count followed by logical-to-physical page IDs.
    std::vector<uint32_t> host_table;
    std::vector<uint8_t> seen;
    uint32_t prefix = 0;
    uint32_t append = 0;
    bool ready = false;

    uint32_t live() const { return host_table[0]; }
    uint32_t row(uint32_t logical) const {
        return host_table[1 + logical / page_rows] * page_rows + logical % page_rows;
    }
};
