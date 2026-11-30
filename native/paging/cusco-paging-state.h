#pragma once

#include "cusco-paging.h"
#include "ggml-cpp.h"

#include <cstdint>
#include <unordered_set>
#include <vector>

struct llama_cusco_paging {
    static constexpr uint32_t page_rows = 64;
    static constexpr uint32_t table_header = 2;

    ggml_context_ptr meta;
    ggml_backend_buffer_ptr buffer;
    ggml_tensor * table = nullptr;
    ggml_backend_dev_t device = nullptr;
    ggml_backend_t backend = nullptr;
    std::unordered_set<const ggml_tensor *> backing;
    uint64_t page_bytes = 0;

    // Graph input: live row count, direct-row mode, then either page IDs
    // or absolute physical row IDs. Its shape and address are mode-independent.
    std::vector<uint32_t> host_table;
    std::vector<uint8_t> seen;
    std::vector<cusco_page_segment> segments;
    uint32_t segment_count = 0;
    uint32_t prefix = 0;
    uint32_t append = 0;
    bool ready = false;
    bool validating = false;

    struct unsupported_graph {};

    uint32_t live() const { return host_table[0]; }
    uint32_t row(uint32_t logical) const {
        const auto * entries = host_table.data() + table_header;
        return host_table[1] ? entries[logical] :
                entries[logical / page_rows] * page_rows + logical % page_rows;
    }
};
