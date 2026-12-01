#pragma once

#include <stdint.h>

struct llama_context;

#ifdef __cplusplus
extern "C" {
#endif

typedef struct cusco_page_segment {
    uint32_t page;
    uint32_t start; // logical row mapped to physical offset zero in page
} cusco_page_segment;

typedef enum cusco_paging_status {
    CUSCO_PAGING_OK,
    CUSCO_PAGING_INCOMPATIBLE,
    CUSCO_PAGING_NOMEM,
    CUSCO_PAGING_BACKEND,
} cusco_paging_status;

// Validate and reserve paged decode graphs on a new, empty context.
// On failure the caller must discard the context.
cusco_paging_status cusco_paging_init(struct llama_context * ctx, uint32_t page_rows);
uint32_t cusco_paging_page_count(struct llama_context * ctx);
uint64_t cusco_paging_page_bytes(struct llama_context * ctx);

// Prepare the next decode, which must be a single microbatch of contiguous
// explicit token positions starting at prefix_rows, all in sequence 0.
// The first segment starts at zero. Each segment ends at the next start (or
// prefix_rows + append_rows for the last) and occupies at most one page.
// The caller owns page allocation and must keep retained prefix rows immutable.
int cusco_paging_bind(struct llama_context * ctx, const cusco_page_segment * segments,
                      uint32_t page_count, uint32_t prefix_rows, uint32_t append_rows);

#ifdef __cplusplus
}
#endif
