#pragma once

#include <stdint.h>

struct llama_context;

#ifdef __cplusplus
extern "C" {
#endif

// Opt in on a new, empty Gemma 4 context. Return 0 on success, -1 on unsupported
// contexts or invalid arguments. This ABI is implemented by the pinned overlay.
int cusco_paging_init(struct llama_context * ctx, uint32_t page_rows);
uint32_t cusco_paging_page_count(struct llama_context * ctx);
uint64_t cusco_paging_page_bytes(struct llama_context * ctx);

// Prepare the next decode, which must be a single microbatch of contiguous
// explicit token positions starting at prefix_rows, all in sequence 0.
// The caller owns page allocation and must keep retained prefix rows immutable.
int cusco_paging_bind(struct llama_context * ctx, const uint32_t * pages,
                      uint32_t page_count, uint32_t prefix_rows, uint32_t append_rows);

// Copy the start of a partially filled page in both KV caches. No branch or
// page-table state changes. The destination must be private to the caller.
int cusco_paging_copy(struct llama_context * ctx, uint32_t from_page,
                      uint32_t to_page, uint32_t live_rows, uint64_t * copied_bytes);

#ifdef __cplusplus
}
#endif
