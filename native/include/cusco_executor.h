#ifndef CUSCO_EXECUTOR_H
#define CUSCO_EXECUTOR_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif

#define CUSCO_EXECUTOR_ABI_VERSION 25u

typedef struct cusco_executor cusco_executor;
typedef struct cusco_representation cusco_representation;

/* Opaque, uniquely owned handles. Only the cancellation signal is thread-safe. */
typedef struct cusco_checkpoint cusco_checkpoint;
typedef struct cusco_prepared_restore cusco_prepared_restore;
typedef struct cusco_prepared_mapping cusco_prepared_mapping;
typedef struct cusco_sampler cusco_sampler;

typedef struct {
    uint32_t abi_version;
    uint32_t has_global_kv;
    uint32_t has_swa;
    uint32_t has_recurrent;
    int32_t n_vocab;
    uint32_t has_mapped_execution;
    uint32_t max_mappings;
    uint32_t training_context_tokens;
} cusco_capabilities;

/* Executor-reported operating point selected at open. Device bytes are the
 * observed accelerator allocation delta across model and context creation;
 * host bytes remain a conservative capacity envelope. */
typedef struct {
    uint64_t model_bytes;
    uint64_t context_bytes;
    uint64_t device_bytes;
    uint64_t host_bytes;
    int32_t gpu_layers;
    int32_t model_layers;
    uint32_t competent;
} cusco_operating_point;
/* Backend allocations for a slot including its shared model.
 * Non-GPU includes pinned host buffers. */
typedef struct {
    uint64_t model;
    uint64_t context;
    uint64_t compute;
} cusco_buffer_bytes;

typedef struct {
    cusco_buffer_bytes gpu;
    cusco_buffer_bytes non_gpu;
} cusco_execution_buffers;

typedef struct {
    float temperature;
    float top_p;
    uint32_t seed;
    /* Optional UTF-8 GBNF grammar. NULL selects unconstrained sampling. */
    const char * grammar;
} cusco_sampler_config;


/* logits is borrowed from the executor and remains valid only until the next
 * mutating executor call or cusco_executor_close. The caller must not free it. */
typedef struct {
    const float * logits;
    size_t logits_len;
    int32_t token;
} cusco_decode_result;

typedef struct {
    uint32_t width;
    uint32_t height;
    const uint8_t * pixels;
    size_t pixels_len;
} cusco_rgb_image;

typedef enum {
    CUSCO_OK = 0,
    CUSCO_INVALID = 1,
    CUSCO_NOMEM = 2,
    CUSCO_BACKEND = 3,
    CUSCO_CANCELLED = 4,
    CUSCO_INCOMPATIBLE = 5,
    CUSCO_ROLLBACK_FAILED = 6,
    CUSCO_BUFFER_TOO_SMALL = 7,
    CUSCO_CONTEXT_LIMIT = 8,
    CUSCO_RESIDENT_POOL_FULL = 9
} cusco_status;

/* On success, writes a uniquely owned executor to out. The caller must close it. */
cusco_status cusco_executor_open(const char *, uint32_t, int32_t, cusco_executor ** out);
/* Selects exactly one GPU by the ID reported by the memory visitor. An unknown
 * or ambiguous ID fails; zero GPU layers explicitly excludes GPU backends. */
cusco_status cusco_executor_open_on_device(
    const char *, uint32_t, int32_t, const char * device_id, cusco_executor ** out);
/* A null device ID uses default placement. Set require_snapshots for image
 * prefill or portable checkpoints; forced residency then fails with CUSCO_INCOMPATIBLE. */
cusco_status cusco_executor_open_with_requirements(
    const char *, uint32_t, int32_t, const char * device_id, uint32_t require_snapshots,
    cusco_executor ** out);
/* Allocates a fresh full-window context over the source's model. The
 * source must remain live and exclusively accessed during creation.
 * The original slot carries the shared weight charge until it closes, when
 * the charge transfers to a survivor. Distinct executors can run concurrently. */
cusco_status cusco_executor_new_slot(const cusco_executor *, cusco_executor ** out);
void cusco_executor_close(cusco_executor *);
cusco_capabilities cusco_executor_capabilities(const cusco_executor *);
cusco_operating_point cusco_executor_operating_point(const cusco_executor *);
/* Incremental cost estimate for a new slot, based on this slot's buffers. */
cusco_operating_point cusco_executor_slot_operating_point(const cusco_executor *);
cusco_execution_buffers cusco_executor_execution_buffers(const cusco_executor *);
/* Reports currently free memory across visible accelerator devices. */
uint64_t cusco_executor_free_accelerator_bytes(void);
/* Device IDs use the backend's stable identifier (e.g. PCI bus ID), with the
 * backend device name as fallback. Counters are reported as-is: zero total can
 * indicate an unavailable reading, and iGPUs can report shared system memory.
 * is_cuda is 0 for other backends; CUDA devices with no reading report 0.0.
 * Visitors run synchronously; strings are borrowed for the call only. */
typedef void (*cusco_accelerator_memory_visitor)(
    void *, const char * device_id, const char * name, uint64_t total_bytes, uint64_t free_bytes,
    uint32_t is_cuda, uint32_t cuda_major, uint32_t cuda_minor);
void cusco_executor_visit_accelerator_memory(cusco_accelerator_memory_visitor, void *);

/* Visits the executor's currently allocated non-host buffers, grouped by GPU.
 * Only the slot carrying the shared weight charge reports weights.
 * The caller must exclusively own the executor for this query. */
typedef void (*cusco_accelerator_allocation_visitor)(
    void *, const char * device_id, uint64_t weights_bytes, uint64_t context_bytes,
    uint64_t compute_bytes);
cusco_status cusco_executor_visit_accelerator_allocations(
    const cusco_executor *, cusco_accelerator_allocation_visitor, void *);

/* Returns 1 on a valid sample and 0 if unavailable. The caller must
 * exclusively own the executor. Used is the active native sequence's
 * maximum logical position plus one (zero if empty); total is its logical
 * context capacity. Neither value counts physical KV cells or host blobs. */
uint32_t cusco_executor_context_slots(
    const cusco_executor *, uint32_t * used, uint32_t * total);

/* Controls process-wide llama.cpp/GGML debug-level output. Informational,
 * warning, and error messages remain enabled. Call before executor use. */
void cusco_executor_set_debug_logging(int32_t enabled);
/* Returns the GGUF general.architecture value reported by llama.cpp. On
 * CUSCO_BUFFER_TOO_SMALL, size receives the required capacity. */
cusco_status cusco_executor_model_architecture(
    const cusco_executor *, char * buffer, size_t capacity, size_t * size);

/* On success, tokens receives a uniquely owned allocation (or NULL when count is
 * zero). Release it exactly once with cusco_executor_tokens_free. */
cusco_status cusco_executor_tokenize(cusco_executor *, const char *, int32_t ** tokens, size_t * count);
void cusco_executor_tokens_free(int32_t * tokens);
/* Renders one token into caller-owned reusable storage. On
 * CUSCO_BUFFER_TOO_SMALL, size receives the required capacity. */
cusco_status cusco_executor_render_token(
    cusco_executor *, int32_t token, uint8_t * buffer, size_t capacity, size_t * size);
/* Returns nonzero when token is model-vocabulary end-of-generation. */
uint32_t cusco_executor_token_is_eog(const cusco_executor *, int32_t token);

/* A sampler is request-owned and tied to the executor that created it. A
 * non-positive temperature selects exact greedy sampling. */
cusco_status cusco_sampler_create(
    cusco_executor *, const cusco_sampler_config *, cusco_sampler ** out);
void cusco_sampler_free(cusco_sampler *);
cusco_status cusco_sampler_sample(
    cusco_sampler *, const float * logits, size_t logits_len, int32_t * token);
/* Mutates executor state. Input tokens are borrowed for the duration of the call. */
cusco_status cusco_executor_decode(cusco_executor *, const int32_t *, size_t, cusco_decode_result *);
/* Read-only preflight after CUSCO_RESIDENT_POOL_FULL. Returns the shortest prefix of
 * ordered candidates whose release makes count tokens fit, or CUSCO_RESIDENT_POOL_FULL
 * if even releasing all candidates is insufficient. Supply distinct, inactive,
 * uniquely held candidates: an ineligible entry in the simulated prefix is invalid. */
cusco_status cusco_executor_plan_resident_eviction(
    const cusco_executor *, size_t count, const cusco_representation * const * candidates,
    size_t candidate_count, size_t * evict);
/* Cold prefill on the active mapping. Reports total and image embedding token counts;
 * the saved mapping position separately tracks the next native decode position.
 * prefer_gpu is a best-effort hint for the request-scoped projector only. */
cusco_status cusco_executor_prefill_images(
    cusco_executor *, const char * projector, const char * prompt, size_t prompt_len,
    const cusco_rgb_image *, size_t image_count, size_t max_output_tokens,
    size_t context_limit, cusco_decode_result *, size_t * prompt_tokens, size_t * image_tokens,
    bool prefer_gpu);

/* Captures an immutable, independently owned snapshot. The caller must free it. */
cusco_status cusco_executor_capture(cusco_executor *, cusco_checkpoint ** out);
void cusco_checkpoint_free(cusco_checkpoint *);
size_t cusco_checkpoint_size(const cusco_checkpoint *);
uint64_t cusco_checkpoint_checksum(const cusco_checkpoint *);

/* Preparation validates and copies checkpoint without changing executor state.
 * On success, out owns a restore tied to the executor's model identity. */
cusco_status cusco_executor_prepare_restore(cusco_executor *, const cusco_checkpoint *, uint64_t, cusco_prepared_restore ** out);
void cusco_prepared_restore_free(cusco_prepared_restore *);

/* Always consumes prepared, on success or failure. Publication is transactional:
 * success installs the prepared state; ordinary failure leaves the prior binding
 * valid. CUSCO_ROLLBACK_FAILED reports that restoring the prior binding also failed. */
cusco_status cusco_executor_commit_restore(cusco_executor *, cusco_prepared_restore * prepared);

/* Published physical state is exposed only through opaque, reference-counted
 * handles. Keep the executor alive until all its representation and prepared
 * mapping handles have been consumed or released. Releasing a handle may defer
 * storage reclamation until the next executor operation. */
typedef struct {
    uint64_t identity;
    uint32_t component_mask;
    uint32_t tier;
    size_t represented_position;
    size_t serialized_bytes;
    uint64_t completion_fence;
} cusco_representation_descriptor;
cusco_status cusco_executor_active_representation(
    cusco_executor *, cusco_representation ** out);
void cusco_representation_retain(cusco_representation *);
void cusco_representation_release(cusco_representation *);
bool cusco_representation_is_unique(const cusco_representation *);
uint64_t cusco_representation_identity(const cusco_representation *);
cusco_status cusco_representation_describe(
    const cusco_representation *, cusco_representation_descriptor * out);
cusco_status cusco_executor_prepare_mapping_fork(
    cusco_executor *, const cusco_representation *, cusco_prepared_mapping ** out);
/* Consume an uncommitted fork without changing the active representation.
 * May run concurrently with operations on its executor; the executor must
 * remain live. Host snapshots are freed here; resident pages are reclaimed
 * by the executor. Do not use the same handle concurrently. */
void cusco_prepared_mapping_free(cusco_prepared_mapping *);
/* Consumes a live prepared mapping on success and on failure, including
 * invalid arguments. Commit must be serialized with operations on its executor. */
cusco_status cusco_executor_commit_mapping(
    cusco_executor *, cusco_prepared_mapping *, cusco_representation ** out);
cusco_status cusco_executor_activate_mapping(
    cusco_executor *, const cusco_representation *);
size_t cusco_executor_mapping_state_size(
    cusco_executor *, const cusco_representation *);
cusco_status cusco_executor_export_mapping(
    cusco_executor *, const cusco_representation *, uint8_t * buffer,
    size_t capacity, size_t * written, size_t * position);
cusco_status cusco_executor_import_mapping(
    cusco_executor *, const uint8_t * buffer, size_t size, size_t position,
    cusco_representation ** out);
uint64_t cusco_executor_active_mapping_identity(const cusco_executor *);
size_t cusco_executor_mapping_count(const cusco_executor *);
uint64_t cusco_executor_reference_switches(const cusco_executor *);
uint64_t cusco_executor_mapping_fork_bytes_copied(const cusco_executor *);
uint64_t cusco_executor_mapping_export_bytes_copied(const cusco_executor *);
uint64_t cusco_executor_mapping_import_bytes_copied(const cusco_executor *);
uint64_t cusco_executor_mapping_bytes_copied(const cusco_executor *);

typedef struct {
    uint32_t page_size;      /* Token rows per physical page. */
    uint32_t capacity_pages;
    uint32_t used_pages;
    uint32_t peak_pages;
    uint32_t shared_pages;   /* Unique pages with more than one path reference. */
    uint64_t mapped_decodes; /* Successful native decode microbatches. */
    uint64_t bytes_per_page;
    uint32_t active_pages;
} cusco_resident_kv_stats;
/* Reclaims dropped inactive handles before reporting utilization. Returns 0
 * for snapshot executors. */
uint32_t cusco_executor_resident_kv_stats(cusco_executor *, cusco_resident_kv_stats *);
/* Read utilization without reclaiming dropped handles. */
uint32_t cusco_executor_resident_page_stats(const cusco_executor *, cusco_resident_kv_stats *);

/* The pinned llama.cpp public API exposes no graph-recapture signal. These
 * calls make that absence explicit instead of reporting a fabricated zero. */
uint32_t cusco_executor_graph_recaptures_supported(const cusco_executor *);
uint64_t cusco_executor_graph_recaptures(const cusco_executor *);
/* Thread-safe request abort signal. The next active or subsequent decode
 * observes cancellation at llama.cpp's abort callback without mutating the
 * last completed sequence state. */
void cusco_executor_cancel(cusco_executor *);
/* Clear a stale abort signal while the caller exclusively owns the executor. */
void cusco_executor_reset_cancel(cusco_executor *);
/* Deterministic proof hooks, not production executor operations. */
cusco_status cusco_executor_replace_state_for_proof(cusco_executor *, const int32_t *, size_t);
void cusco_executor_cancel_next_decode_for_proof(cusco_executor *);

#ifdef __cplusplus
}
#endif
#endif
