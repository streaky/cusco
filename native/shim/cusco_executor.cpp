#include "cusco_executor.h"
#include "llama.h"
// Upstream staging API: recheck llama_get_memory_breakdown and
// llama_memory_breakdown_data when updating the pinned llama.cpp revision.
#include "llama-ext.h"
#include "ggml-backend.h"
#include "gguf.h"
#include "mtmd-helper.h"
#include "../paging/cusco-paging.h"
#include <algorithm>
#include <atomic>
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#if defined(__linux__)
#include <dlfcn.h>
#endif
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <unordered_set>
#include <vector>

static bool is_gpu(ggml_backend_dev_t device) {
    if (!device) {
        return false;
    }
    const auto type = ggml_backend_dev_type(device);
    return type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU;
}

static const char * stable_device_id(const ggml_backend_dev_props & props) {
    return props.device_id && *props.device_id ? props.device_id : props.name;
}

struct accelerator_capability {
    bool cuda = false;
    uint32_t major = 0;
    uint32_t minor = 0;
};

static accelerator_capability cuda_capability(ggml_backend_dev_t device, const char * pci_id) {
    const auto registry = ggml_backend_dev_backend_reg(device);
    if (!registry || strcmp(ggml_backend_reg_name(registry), "CUDA") != 0) {
        return {};
    }
    accelerator_capability capability{true, 0, 0};
#if defined(__linux__)
    // The pinned CUDA backend exposes its physical PCI identity, but no SM query.
    // Load the driver only for CUDA devices; CPU builds need no CUDA headers or libraries.
    struct cuda_driver {
        using init_fn = int (*)(unsigned int);
        using device_by_pci_fn = int (*)(int *, const char *);
        using attribute_fn = int (*)(int *, int, int);

        void * library = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
        device_by_pci_fn device_by_pci = nullptr;
        attribute_fn attribute = nullptr;

        cuda_driver() {
            if (!library) {
                return;
            }
            const auto init = reinterpret_cast<init_fn>(dlsym(library, "cuInit"));
            if (init && init(0) == 0) {
                device_by_pci = reinterpret_cast<device_by_pci_fn>(
                    dlsym(library, "cuDeviceGetByPCIBusId"));
                attribute = reinterpret_cast<attribute_fn>(dlsym(library, "cuDeviceGetAttribute"));
            }
        }
    };
    if (!pci_id || !*pci_id) {
        return capability;
    }
    static const cuda_driver driver;
    if (!driver.device_by_pci || !driver.attribute) {
        return capability;
    }
    // b10273 appends "-v<N>" to the physical PCI ID for split virtual devices.
    char physical_pci_id[32];
    if (const char * suffix = strrchr(pci_id, '-');
        suffix && suffix[1] == 'v' && suffix[2] &&
        suffix[2 + strspn(suffix + 2, "0123456789")] == '\0') {
        const auto length = static_cast<size_t>(suffix - pci_id);
        if (length == 0 || length >= sizeof(physical_pci_id)) {
            return capability;
        }
        memcpy(physical_pci_id, pci_id, length);
        physical_pci_id[length] = '\0';
        pci_id = physical_pci_id;
    }
    // CUDA Driver API CUdevice_attribute values.
    constexpr int compute_capability_major = 75;
    constexpr int compute_capability_minor = 76;
    int cuda_device = 0, major = 0, minor = 0;
    if (driver.device_by_pci(&cuda_device, pci_id) == 0 &&
        driver.attribute(&major, compute_capability_major, cuda_device) == 0 &&
        driver.attribute(&minor, compute_capability_minor, cuda_device) == 0 &&
        major > 0 && minor >= 0) {
        capability.major = static_cast<uint32_t>(major);
        capability.minor = static_cast<uint32_t>(minor);
    }
#else
    (void)pci_id;
#endif
    return capability;
}

static ggml_backend_dev_t find_accelerator(const char * id) {
    ggml_backend_dev_t match = nullptr;
    const size_t count = ggml_backend_dev_count();
    for (size_t index = 0; index < count; ++index) {
        const auto device = ggml_backend_dev_get(index);
        if (!is_gpu(device)) {
            continue;
        }
        ggml_backend_dev_props props{};
        ggml_backend_dev_get_props(device, &props);
        const char * device_id = stable_device_id(props);
        if (device_id && strcmp(id, device_id) == 0) {
            if (match) {
                return nullptr;
            }
            match = device;
        }
    }
    return match;
}

static bool native_debug_enabled = false;

static void cusco_log_callback(
    enum ggml_log_level level,
    const char * text,
    void * debug_enabled) {
    if (level == GGML_LOG_LEVEL_DEBUG && !*static_cast<const bool *>(debug_enabled)) {
        return;
    }
    fputs(text, stderr);
}

struct cusco_checkpoint {
    std::vector<uint8_t> bytes;
    uint64_t model_identity;
    size_t position;
};

struct cusco_prepared_restore {
    std::vector<uint8_t> bytes;
    uint64_t model_identity;
    size_t position;
};

struct cusco_executor;

struct cusco_representation {
    cusco_executor * owner;
    uint32_t mapping;
    uint64_t identity;
    std::atomic_uint32_t references;
    uint64_t completion_fence;
    mutable std::vector<uint8_t> state;
};

struct cusco_prepared_mapping {
    cusco_executor * owner;
    uint32_t mapping;
    size_t position;
    std::atomic_bool * resident_abandoned;
    std::vector<uint8_t> state;
    std::vector<int32_t> mock_state;
};

constexpr uint32_t resident_page_rows = 64;

struct resident_kv {
    resident_kv(uint32_t pages, uint64_t bytes_per_page)
        : references(pages), stats{resident_page_rows, pages, 0, 0, 0, 0, bytes_per_page, 0} {
        free_pages.reserve(pages);
        for (uint32_t page = pages; page != 0; --page) {
            free_pages.push_back(page - 1);
        }
        paths.try_emplace(0);
    }

    uint32_t acquire() {
        const auto page = free_pages.back();
        free_pages.pop_back();
        references[page] = 1;
        ++stats.used_pages;
        return page;
    }

    void retain(uint32_t page) {
        stats.shared_pages += ++references[page] == 2;
    }

    void release(uint32_t page) {
        auto & count = references[page];
        stats.shared_pages -= count == 2;
        if (--count == 0) {
            free_pages.push_back(page);
            --stats.used_pages;
        }
    }

    void erase(uint32_t mapping) {
        const auto path = paths.find(mapping);
        if (path != paths.end()) {
            for (const auto & segment : path->second) {
                release(segment.page);
            }
            paths.erase(path);
        }
    }

    std::vector<uint32_t> free_pages;
    std::vector<size_t> references;
    std::unordered_map<uint32_t, std::vector<cusco_page_segment>> paths;
    cusco_resident_kv_stats stats;
};

struct shared_model {
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model{nullptr, llama_model_free};
    // Protects weight attribution only; never held during backend work.
    std::mutex slots_mutex;
    cusco_executor * slots = nullptr;
    bool restrict_device = false;
    ggml_backend_dev_t selected = nullptr;
};

struct cusco_executor {
    // Kept alive until this slot's context has synchronized and been freed.
    std::shared_ptr<shared_model> shared;
    cusco_executor * next_slot;
    llama_model * model;
    llama_context * ctx;
    const llama_vocab * vocab;
    std::unique_ptr<resident_kv> resident;
    uint64_t model_identity;
    std::vector<float> logits;
    std::vector<int32_t> mock_state;
    std::unordered_map<uint32_t, std::vector<int32_t>> mock_mappings;
    std::unordered_map<uint32_t, int32_t> block_table;
    std::unordered_map<uint32_t, size_t> positions;
    std::unordered_set<uint32_t> published_mappings;
    std::unordered_map<uint32_t, cusco_representation *> representations;
    // Node addresses stay stable as the map grows. Only the executor erases
    // nodes; a dropped handle publishes abandonment through its node's flag.
    std::unordered_map<uint32_t, std::atomic_bool> resident_forks;
    uint32_t active_mapping;
    uint32_t next_mapping;
    // Logical mappings lease native sequence zero only while active.
    uint64_t mapping_epoch;
    cusco_execution_buffers buffers;
    uint32_t requested_context;
    uint64_t reference_switches;
    uint64_t mapping_fork_bytes_copied;
    uint64_t mapping_export_bytes_copied;
    uint64_t mapping_import_bytes_copied;
    uint64_t completion_fence;
    std::atomic_bool cancel;
    std::atomic_bool mappings_dirty{false};
    int32_t gpu_layers;
};

static bool charges_weights(const cusco_executor * executor) {
    std::lock_guard<std::mutex> lock(executor->shared->slots_mutex);
    return executor->shared->slots == executor;
}

struct cusco_sampler {
    cusco_executor * owner;
    llama_sampler * raw;
};

static uint64_t hash_bytes(const uint8_t * p, size_t n) {
    uint64_t h = 1469598103934665603ULL;
    for (size_t i = 0; i < n; ++i) {
        h ^= p[i];
        h *= 1099511628211ULL;
    }
    return h;
}

static bool is_mock(const cusco_executor * e) {
    return e->model == nullptr;
}

static void reclaim_unreferenced_representations(cusco_executor *);

static bool abort_decode(void * p) {
    return static_cast<cusco_executor *>(p)->cancel.exchange(false);
}

void cusco_executor_set_debug_logging(int32_t enabled) {
    native_debug_enabled = enabled != 0;
    llama_log_set(cusco_log_callback, &native_debug_enabled);
}

static void init_backend() {
    static std::once_flag initialized;
    std::call_once(initialized, llama_backend_init);
}

uint64_t cusco_executor_free_accelerator_bytes(void) {
    init_backend();
    uint64_t available = 0;
    const size_t count = ggml_backend_dev_count();
    for (size_t index = 0; index < count; ++index) {
        auto device = ggml_backend_dev_get(index);
        if (is_gpu(device)) {
            size_t free = 0, total = 0;
            ggml_backend_dev_memory(device, &free, &total);
            available += free;
        }
    }
    return available;
}

void cusco_executor_visit_accelerator_memory(
    cusco_accelerator_memory_visitor visit, void * data) {
    if (!visit) {
        return;
    }
    init_backend();
    const size_t count = ggml_backend_dev_count();
    for (size_t index = 0; index < count; ++index) {
        const auto device = ggml_backend_dev_get(index);
        if (!is_gpu(device)) {
            continue;
        }
        ggml_backend_dev_props props{};
        ggml_backend_dev_get_props(device, &props);
        const char * name = props.description && *props.description ? props.description : props.name;
        const auto capability = cuda_capability(device, props.device_id);
        visit(data, stable_device_id(props), name, props.memory_total, props.memory_free,
              capability.cuda, capability.major, capability.minor);
    }
}

cusco_status cusco_executor_visit_accelerator_allocations(
    const cusco_executor * executor, cusco_accelerator_allocation_visitor visit, void * data) try {
    if (!executor || !visit) {
        return CUSCO_INVALID;
    }
    if (is_mock(executor)) {
        return CUSCO_OK;
    }

    const bool charge_weights = charges_weights(executor);
    std::unordered_map<ggml_backend_dev_t, llama_memory_breakdown_data> allocations;
    for (const auto & [buft, bytes] : llama_get_memory_breakdown(executor->ctx)) {
        const auto weights = charge_weights ? bytes.model : 0;
        if (weights + bytes.context + bytes.compute == 0 || ggml_backend_buft_is_host(buft)) {
            continue;
        }
        const auto device = ggml_backend_buft_get_device(buft);
        if (!is_gpu(device)) {
            continue;
        }
        auto & allocation = allocations[device];
        allocation.model += weights;
        allocation.context += bytes.context;
        allocation.compute += bytes.compute;
    }
    for (const auto & [device, bytes] : allocations) {
        ggml_backend_dev_props props{};
        ggml_backend_dev_get_props(device, &props);
        visit(data, stable_device_id(props), bytes.model, bytes.context, bytes.compute);
    }
    return CUSCO_OK;
} catch (const std::bad_alloc &) {
    return CUSCO_NOMEM;
} catch (...) {
    return CUSCO_BACKEND;
}

uint32_t cusco_executor_context_slots(
    const cusco_executor * executor, uint32_t * used, uint32_t * total) {
    if (!executor || !executor->ctx || !used || !total) {
        return 0;
    }
    const auto memory = llama_get_memory(executor->ctx);
    const uint32_t capacity = llama_n_ctx_seq(executor->ctx);
    if (!memory || capacity == 0) {
        return 0;
    }
    if (executor->resident) {
        *used = static_cast<uint32_t>(executor->positions.at(executor->active_mapping));
        *total = executor->resident->stats.capacity_pages * resident_page_rows;
        return 1;
    }
    // The shim maps only the active representation onto native sequence zero.
    // Use native metadata rather than saved mapping positions: an interrupted
    // decode can leave partial progress in the backend.
    const llama_pos last = llama_memory_seq_pos_max(memory, 0);
    if (last < -1 || (last >= 0 && static_cast<uint32_t>(last) >= capacity)) {
        return 0;
    }
    *used = last < 0 ? 0 : static_cast<uint32_t>(last) + 1;
    *total = capacity;
    return 1;
}

static cusco_status create_slot(
    std::shared_ptr<shared_model> shared, uint64_t identity, uint32_t n_ctx,
    int32_t gpu_layers, bool resident_requested, cusco_executor ** out) {
    auto executor = std::unique_ptr<cusco_executor, decltype(&cusco_executor_close)>(
        new cusco_executor{}, cusco_executor_close);
    executor->shared = std::move(shared);
    executor->model = executor->shared->model.get();
    executor->model_identity = identity;
    executor->requested_context = n_ctx;
    executor->gpu_layers = gpu_layers;
    executor->block_table.emplace(0, 0);
    executor->positions.emplace(0, 0);
    executor->published_mappings.insert(0);
    auto root = std::unique_ptr<cusco_representation>(
        new cusco_representation{executor.get(), 0, 0, resident_requested ? 0u : 1u, 0, {}});
    executor->representations.emplace(0, root.get());
    root.release();
    executor->next_mapping = 1;
    executor->mapping_epoch = 1;

    if (executor->model) {
        // The pinned backend's test-thread-safety.cpp creates single-sequence
        // contexts over the same model and decodes concurrently. Each context
        // creates its own scheduler/backends; CUDA streams, graph captures
        // (Relaxed mode) and allocator pools belong to those backend instances.
        auto params = llama_context_default_params();
        params.n_ctx = n_ctx;
        params.n_batch = n_ctx;
        params.n_seq_max = 1;
        params.swa_full = true;
        if (resident_requested) {
            params.kv_unified = params.offload_kqv = true;
            params.type_k = params.type_v = GGML_TYPE_F16;
            params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        }
        executor->ctx = llama_init_from_model(executor->model, params);
        if (!executor->ctx) {
            return CUSCO_BACKEND;
        }
        if (resident_requested) {
#if defined(CUSCO_RESIDENT_KV_BRANCHES) && CUSCO_RESIDENT_KV_BRANCHES
            if (llama_n_ctx(executor->ctx) != n_ctx || llama_n_ctx_seq(executor->ctx) != n_ctx) {
                return CUSCO_INCOMPATIBLE;
            }
            switch (cusco_paging_init(executor->ctx, resident_page_rows)) {
                case CUSCO_PAGING_OK: break;
                case CUSCO_PAGING_INCOMPATIBLE: return CUSCO_INCOMPATIBLE;
                case CUSCO_PAGING_NOMEM: return CUSCO_NOMEM;
                default: return CUSCO_BACKEND;
            }
            const auto pages = cusco_paging_page_count(executor->ctx);
            const auto bytes_per_page = cusco_paging_page_bytes(executor->ctx);
            if (pages != n_ctx / resident_page_rows || bytes_per_page == 0) {
                return CUSCO_BACKEND;
            }
            executor->resident = std::make_unique<resident_kv>(pages, bytes_per_page);
#else
            return CUSCO_INCOMPATIBLE;
#endif
        }
        executor->vocab = llama_model_get_vocab(executor->model);
        auto & buffers = executor->buffers;
        for (const auto & [buft, bytes] : llama_get_memory_breakdown(executor->ctx)) {
            if (bytes.total() == 0) {
                continue;
            }
            const auto device = ggml_backend_buft_get_device(buft);
            if (ggml_backend_buft_is_host(buft) || !is_gpu(device)) {
                buffers.non_gpu.model += bytes.model;
                buffers.non_gpu.context += bytes.context;
                buffers.non_gpu.compute += bytes.compute;
                continue;
            }
            if (executor->shared->restrict_device &&
                (gpu_layers == 0 || device != executor->shared->selected)) {
                return CUSCO_BACKEND;
            }
            buffers.gpu.model += bytes.model;
            buffers.gpu.context += bytes.context;
            buffers.gpu.compute += bytes.compute;
        }
        if (gpu_layers != 0 && executor->shared->selected && buffers.gpu.model == 0) {
            return CUSCO_BACKEND;
        }
        llama_set_abort_callback(executor->ctx, abort_decode, executor.get());
    }
    {
        std::lock_guard<std::mutex> lock(executor->shared->slots_mutex);
        auto *& head = executor->shared->slots;
        if (head) {
            executor->next_slot = head->next_slot;
            head->next_slot = executor.get();
        } else {
            head = executor.get();
        }
    }
    *out = executor.release();
    return CUSCO_OK;
}

static constexpr bool resident_candidate(
    bool enabled, bool require_snapshots, uint32_t n_ctx, int32_t gpu_layers) {
    return enabled && !require_snapshots && gpu_layers != 0
        && n_ctx != 0 && n_ctx % 256 == 0 && n_ctx <= std::numeric_limits<llama_pos>::max();
}

static constexpr bool needs_block_count(int32_t gpu_layers) {
    return gpu_layers > 0 && gpu_layers < std::numeric_limits<int32_t>::max();
}

// Cusco budgets transformer blocks. llama.cpp also counts the output layer.
static constexpr int32_t llama_offload_layers(int32_t gpu_layers, uint32_t blocks) {
    return needs_block_count(gpu_layers) && static_cast<uint32_t>(gpu_layers) == blocks
        ? gpu_layers + 1 : gpu_layers;
}

static constexpr bool retry_snapshot(cusco_status resident_status, bool resident_forced) {
    return resident_status == CUSCO_INCOMPATIBLE && !resident_forced;
}

// Check the production selection rules in every native build without a GPU,
// model file, or changing the process environment.
static_assert(resident_candidate(true, false, 256, 24));
static_assert(!resident_candidate(false, false, 256, 24));
static_assert(!resident_candidate(true, true, 256, 24));
static_assert(!resident_candidate(true, false, 256, 0));
static_assert(!resident_candidate(true, false, 0, 24));
static_assert(!resident_candidate(true, false, 257, 24));
static_assert(!resident_candidate(true, false, uint32_t{1} << 31, 24));
static_assert(llama_offload_layers(35, 35) == 36);
static_assert(llama_offload_layers(34, 35) == 34);
static_assert(llama_offload_layers(0, 0) == 0);
static_assert(llama_offload_layers(-1, 0) == -1);
static_assert(llama_offload_layers(std::numeric_limits<int32_t>::max(), 0) == std::numeric_limits<int32_t>::max());
static_assert(retry_snapshot(CUSCO_INCOMPATIBLE, false));
static_assert(!retry_snapshot(CUSCO_INCOMPATIBLE, true));
static_assert(!retry_snapshot(CUSCO_BACKEND, false));
static_assert(!retry_snapshot(CUSCO_OK, false));

#if defined(CUSCO_RESIDENT_KV_BRANCHES) && CUSCO_RESIDENT_KV_BRANCHES
static ggml_backend_dev_t paging_device(ggml_backend_dev_t selected) {
    if (!selected) {
        for (size_t index = 0; index < ggml_backend_dev_count(); ++index) {
            const auto device = ggml_backend_dev_get(index);
            if (!is_gpu(device)) continue;
            if (selected) return nullptr;
            selected = device;
        }
    }
    const auto reg = selected ? ggml_backend_dev_backend_reg(selected) : nullptr;
    return reg && ggml_backend_reg_get_proc_address(reg, "cusco_paging_supported") ? selected : nullptr;
}
#endif

static uint32_t gguf_block_count(const char * path) {
    const std::unique_ptr<gguf_context, decltype(&gguf_free)> metadata(
        gguf_init_from_file(path, {true, nullptr}), gguf_free);
    if (!metadata) return 0;
    const auto arch = gguf_find_key(metadata.get(), "general.architecture");
    if (arch < 0 || gguf_get_kv_type(metadata.get(), arch) != GGUF_TYPE_STRING) return 0;
    std::string key = gguf_get_val_str(metadata.get(), arch);
    key += ".block_count";
    const auto blocks = gguf_find_key(metadata.get(), key.c_str());
    return blocks >= 0 && gguf_get_kv_type(metadata.get(), blocks) == GGUF_TYPE_UINT32
        ? gguf_get_val_u32(metadata.get(), blocks) : 0;
}

static cusco_status open_executor(
    const char * path,
    uint32_t n_ctx,
    int32_t gpu_layers,
    const char * device_id,
    bool require_snapshots,
    cusco_executor ** out) try {
    if (!path || !out) {
        return CUSCO_INVALID;
    }
    *out = nullptr;
    const auto identity = hash_bytes(reinterpret_cast<const uint8_t *>(path), strlen(path));
    const char * resident_flag = std::getenv("CUSCO_RESIDENT_KV_BRANCHES");
    const bool resident_forced = resident_flag && strcmp(resident_flag, "1") == 0;
    if (require_snapshots && resident_forced) {
        return CUSCO_INCOMPATIBLE;
    }
    // Deterministic backend for model-free ABI lifecycle tests.
    if (strcmp(path, "mock://deterministic") == 0) {
        if (device_id) {
            return CUSCO_INVALID;
        }
        return create_slot(std::make_shared<shared_model>(), identity, n_ctx, 0, false, out);
    }

    init_backend();
    // For explicit CPU offload, validate the policy's device but pass an
    // empty list: llama otherwise initializes GPU backends even at zero layers.
    ggml_backend_dev_t devices[] = {nullptr, nullptr};
    ggml_backend_dev_t selected = nullptr;
    if (device_id) {
        selected = *device_id ? find_accelerator(device_id) : nullptr;
        if (!selected) {
            return CUSCO_INVALID;
        }
        if (gpu_layers != 0) {
            devices[0] = selected;
        }
    }
    const auto blocks = needs_block_count(gpu_layers) ? gguf_block_count(path) : 0;
    if (needs_block_count(gpu_layers) && blocks == 0) {
        return CUSCO_BACKEND;
    }
    bool try_resident = false;
#if defined(CUSCO_RESIDENT_KV_BRANCHES) && CUSCO_RESIDENT_KV_BRANCHES
    const auto resident_device = resident_candidate(!resident_flag || resident_forced,
        require_snapshots, n_ctx, gpu_layers) ? paging_device(devices[0]) : nullptr;
    try_resident = resident_device && (gpu_layers < 0 || static_cast<uint32_t>(gpu_layers) >= blocks);
    if (resident_forced && try_resident) {
        devices[0] = resident_device;
    }
#endif
    if (resident_forced && !try_resident) {
        return CUSCO_INCOMPATIBLE;
    }
    auto model_params = llama_model_default_params();
    model_params.n_gpu_layers = llama_offload_layers(gpu_layers, blocks);
    model_params.check_tensors = true;
    if (device_id || gpu_layers == 0 || resident_forced) {
        // The context uses the model's device list for backend initialization,
        // scheduling and buffers. Do not use the backend registry ordinal.
        model_params.devices = devices;
        model_params.split_mode = LLAMA_SPLIT_MODE_NONE;
        model_params.main_gpu = 0;
    }
    auto shared = std::make_shared<shared_model>();
    shared->restrict_device = device_id || gpu_layers == 0 || resident_forced;
    shared->selected = selected ? selected : devices[0];
    shared->model.reset(llama_model_load_from_file(path, model_params));
    if (!shared->model) {
        return CUSCO_BACKEND;
    }
    if (try_resident) {
        const auto * model = shared->model.get();
        const bool compatible_model = llama_model_has_decoder(model) && !llama_model_has_encoder(model)
            && !llama_model_is_recurrent(model) && !llama_model_is_hybrid(model)
            && (gpu_layers < 0 || gpu_layers >= llama_model_n_layer(model));
        const auto placed_layers = device_id && gpu_layers < 0 ? llama_model_n_layer(model) : gpu_layers;
        const auto status = compatible_model
            ? create_slot(shared, identity, n_ctx, placed_layers, true, out)
            : CUSCO_INCOMPATIBLE;
        if (!retry_snapshot(status, resident_forced)) {
            return status;
        }
    }
    const int32_t placed_layers = device_id && gpu_layers < 0
        ? llama_model_n_layer(shared->model.get())
        : gpu_layers;
    return create_slot(std::move(shared), identity, n_ctx, placed_layers, false, out);
} catch (const std::bad_alloc &) {
    return CUSCO_NOMEM;
} catch (...) {
    return CUSCO_BACKEND;
}

cusco_status cusco_executor_open(
    const char * path, uint32_t n_ctx, int32_t gpu_layers, cusco_executor ** out) {
    return open_executor(path, n_ctx, gpu_layers, nullptr, false, out);
}

cusco_status cusco_executor_open_on_device(
    const char * path, uint32_t n_ctx, int32_t gpu_layers, const char * device_id,
    cusco_executor ** out) {
    if (!device_id) {
        if (out) {
            *out = nullptr;
        }
        return CUSCO_INVALID;
    }
    return open_executor(path, n_ctx, gpu_layers, device_id, false, out);
}

cusco_status cusco_executor_open_with_requirements(
    const char * path, uint32_t n_ctx, int32_t gpu_layers, const char * device_id,
    uint32_t require_snapshots, cusco_executor ** out) {
    return open_executor(path, n_ctx, gpu_layers, device_id, require_snapshots != 0, out);
}

cusco_status cusco_executor_new_slot(const cusco_executor * source, cusco_executor ** out) try {
    if (!out) {
        return CUSCO_INVALID;
    }
    *out = nullptr;
    if (!source) {
        return CUSCO_INVALID;
    }
    return create_slot(source->shared, source->model_identity, source->requested_context,
        source->gpu_layers, source->resident != nullptr, out);
} catch (const std::bad_alloc &) {
    return CUSCO_NOMEM;
} catch (...) {
    return CUSCO_BACKEND;
}

void cusco_executor_close(cusco_executor * executor) {
    if (!executor) {
        return;
    }
    for (const auto & [_, representation] : executor->representations) {
        representation->owner = nullptr;
        delete representation;
    }
    if (executor->ctx) {
        llama_free(executor->ctx);
    }
    if (executor->shared) {
        std::lock_guard<std::mutex> lock(executor->shared->slots_mutex);
        auto ** link = &executor->shared->slots;
        while (*link && *link != executor) {
            link = &(*link)->next_slot;
        }
        if (*link) {
            *link = executor->next_slot;
        }
    }
    delete executor;
}

static constexpr uint32_t model_component_mask_from_flags(bool recurrent, bool hybrid, bool has_swa) {
    return ((!recurrent || hybrid) ? 1u : 0u)
        | (has_swa ? 2u : 0u)
        | ((recurrent || hybrid) ? 4u : 0u);
}

static_assert(model_component_mask_from_flags(false, false, false) == 1u);
static_assert(model_component_mask_from_flags(false, false, true) == 3u);
static_assert(model_component_mask_from_flags(true, false, false) == 4u);
static_assert(model_component_mask_from_flags(true, false, true) == 6u);
static_assert(model_component_mask_from_flags(false, true, false) == 5u);
static_assert(model_component_mask_from_flags(false, true, true) == 7u);
static_assert(model_component_mask_from_flags(true, true, false) == 5u);
static_assert(model_component_mask_from_flags(true, true, true) == 7u);

static uint32_t model_component_mask(const cusco_executor * executor) {
    if (is_mock(executor)) {
        return 7;
    }
    return model_component_mask_from_flags(
        llama_model_is_recurrent(executor->model),
        llama_model_is_hybrid(executor->model),
        llama_model_n_swa(executor->model) > 0);
}

cusco_capabilities cusco_executor_capabilities(const cusco_executor * executor) {
    const uint32_t components = model_component_mask(executor);
    if (is_mock(executor)) {
        return {CUSCO_EXECUTOR_ABI_VERSION, components & 1u, components & 2u,
            components & 4u, 256, 1, 1, UINT32_MAX};
    }
    return {
        CUSCO_EXECUTOR_ABI_VERSION,
        components & 1u,
        components & 2u,
        components & 4u,
        llama_vocab_n_tokens(executor->vocab),
        1,
        1,
        static_cast<uint32_t>(std::max(0, llama_model_n_ctx_train(executor->model))),
    };
}

cusco_status cusco_executor_model_architecture(
    const cusco_executor * executor,
    char * buffer,
    size_t capacity,
    size_t * size) try {
    if (!executor || !size || (!buffer && capacity != 0)) {
        return CUSCO_INVALID;
    }
    if (is_mock(executor)) {
        constexpr char architecture[] = "gemma4";
        constexpr size_t required = sizeof(architecture) - 1;
        *size = required;
        if (capacity < required) {
            return CUSCO_BUFFER_TOO_SMALL;
        }
        std::memcpy(buffer, architecture, required);
        return CUSCO_OK;
    }
    const int32_t written = llama_model_meta_val_str(
        executor->model, "general.architecture", buffer, capacity);
    if (written < 0) {
        *size = static_cast<size_t>(-written);
        return CUSCO_BUFFER_TOO_SMALL;
    }
    if (written == 0) {
        return CUSCO_BACKEND;
    }
    *size = static_cast<size_t>(written);
    return CUSCO_OK;
} catch (...) {
    return CUSCO_BACKEND;
}

static constexpr bool competent_gpu_placement(int32_t layers, int32_t blocks, cusco_execution_buffers buffers) {
    return blocks > 0 && (layers < 0 || layers >= blocks)
        && buffers.gpu.model != 0 && buffers.gpu.compute != 0
        && buffers.gpu.context != 0 && buffers.non_gpu.context == 0;
}

static_assert(competent_gpu_placement(35, 35, {{1, 1, 1}, {2, 0, 1}}));
static_assert(competent_gpu_placement(-1, 35, {{1, 1, 1}, {0, 0, 0}}));
static_assert(!competent_gpu_placement(34, 35, {{1, 1, 1}, {0, 0, 0}}));
static_assert(!competent_gpu_placement(35, 35, {{1, 1, 1}, {0, 1, 0}}));
static_assert(!competent_gpu_placement(35, 35, {{1, 1, 0}, {0, 0, 1}}));
static_assert(!competent_gpu_placement(35, 35, {{0, 0, 0}, {1, 1, 1}}));

static cusco_operating_point operating_point(const cusco_executor * executor, bool charge_weights) {
    if (is_mock(executor)) {
        return {0, 0, 0, 0, 0, 0, 0};
    }
    const uint64_t model_bytes = charge_weights
        ? llama_model_size(executor->model)
        : 0;
    const uint64_t context_bytes = executor->resident
        ? executor->resident->stats.bytes_per_page * executor->resident->stats.capacity_pages
        : llama_state_get_size(executor->ctx);
    const int32_t model_layers = llama_model_n_layer(executor->model);
    const auto & [gpu, non_gpu] = executor->buffers;
    return {
        model_bytes,
        context_bytes,
        gpu.context + gpu.compute + (charge_weights ? gpu.model : 0),
        non_gpu.context + non_gpu.compute + (charge_weights ? non_gpu.model : 0),
        executor->gpu_layers,
        model_layers,
        competent_gpu_placement(executor->gpu_layers, model_layers, executor->buffers) ? 1u : 0u,
    };
}

cusco_operating_point cusco_executor_operating_point(const cusco_executor * executor) {
    return operating_point(executor, charges_weights(executor));
}

cusco_operating_point cusco_executor_slot_operating_point(const cusco_executor * executor) {
    return operating_point(executor, false);
}

cusco_execution_buffers cusco_executor_execution_buffers(const cusco_executor * executor) {
    return executor->buffers;
}

cusco_status cusco_executor_tokenize(
    cusco_executor * executor,
    const char * text,
    int32_t ** out,
    size_t * count) try {
    if (!executor || !text || !out || !count) {
        return CUSCO_INVALID;
    }
    *out = nullptr;
    *count = 0;
    if (is_mock(executor)) {
        const size_t size = strlen(text);
        if (size == 0) {
            return CUSCO_OK;
        }
        auto * tokens = new (std::nothrow) int32_t[size];
        if (!tokens) {
            return CUSCO_NOMEM;
        }
        for (size_t i = 0; i < size; ++i) {
            tokens[i] = static_cast<uint8_t>(text[i]);
        }
        *out = tokens;
        *count = size;
        return CUSCO_OK;
    }

    int size = llama_tokenize(
        executor->vocab,
        text,
        strlen(text),
        nullptr,
        0,
        llama_vocab_get_add_bos(executor->vocab),
        true);
    if (size >= 0) {
        return CUSCO_BACKEND;
    }
    size = -size;
    auto * tokens = new (std::nothrow) int32_t[size];
    if (!tokens) {
        return CUSCO_NOMEM;
    }
    const int written = llama_tokenize(
        executor->vocab,
        text,
        strlen(text),
        tokens,
        size,
        llama_vocab_get_add_bos(executor->vocab),
        true);
    if (written < 0) {
        delete[] tokens;
        return CUSCO_BACKEND;
    }
    *out = tokens;
    *count = written;
    return CUSCO_OK;
} catch (const std::bad_alloc &) {
    return CUSCO_NOMEM;
} catch (...) {
    return CUSCO_BACKEND;
}

uint32_t cusco_executor_token_is_eog(const cusco_executor * executor, int32_t token) {
    if (!executor) {
        return 0;
    }
    if (is_mock(executor)) {
        return token == 1 || token == 106 ? 1u : 0u;
    }
    return llama_vocab_is_eog(executor->vocab, token) ? 1u : 0u;
}

void cusco_executor_tokens_free(int32_t * tokens) {
    delete[] tokens;
}

cusco_status cusco_executor_render_token(
    cusco_executor * executor,
    int32_t token,
    uint8_t * buffer,
    size_t capacity,
    size_t * size) try {
    if (!executor || !size || (!buffer && capacity != 0)) {
        return CUSCO_INVALID;
    }
    if (is_mock(executor)) {
        char encoded[32];
        const auto result = std::to_chars(encoded, encoded + sizeof(encoded), token);
        if (result.ec != std::errc()) {
            return CUSCO_BACKEND;
        }
        const size_t required = static_cast<size_t>(result.ptr - encoded);
        *size = required;
        if (capacity < required) {
            return CUSCO_BUFFER_TOO_SMALL;
        }
        memcpy(buffer, encoded, required);
        return CUSCO_OK;
    }
    const int32_t required =
        llama_token_to_piece(executor->vocab, token, nullptr, 0, 0, true);
    if (required >= 0) {
        return CUSCO_BACKEND;
    }
    *size = static_cast<size_t>(-required);
    if (capacity < *size) {
        return CUSCO_BUFFER_TOO_SMALL;
    }
    const int32_t written = llama_token_to_piece(
        executor->vocab, token, reinterpret_cast<char *>(buffer), capacity, 0, true);
    if (written < 0) {
        return CUSCO_BACKEND;
    }
    *size = static_cast<size_t>(written);
    return CUSCO_OK;
} catch (...) {
    return CUSCO_BACKEND;
}

cusco_status cusco_sampler_create(
    cusco_executor * executor,
    const cusco_sampler_config * config,
    cusco_sampler ** out) try {
    if (!executor || !config || !out || config->top_p <= 0.0F || config->top_p > 1.0F) {
        return CUSCO_INVALID;
    }
    *out = nullptr;
    llama_sampler * raw = nullptr;
    if (!is_mock(executor)) {
        const bool constrained = config->grammar && config->grammar[0] != '\0';
        if (!constrained && config->temperature <= 0.0F) {
            raw = llama_sampler_init_greedy();
        } else {
            raw = llama_sampler_chain_init(llama_sampler_chain_default_params());
            if (!raw) {
                return CUSCO_NOMEM;
            }
            if (constrained) {
                auto * grammar = llama_sampler_init_grammar(
                    executor->vocab, config->grammar, "root");
                if (!grammar) {
                    llama_sampler_free(raw);
                    return CUSCO_INVALID;
                }
                llama_sampler_chain_add(raw, grammar);
            }
            if (config->temperature <= 0.0F) {
                auto * greedy = llama_sampler_init_greedy();
                if (!greedy) {
                    llama_sampler_free(raw);
                    return CUSCO_NOMEM;
                }
                llama_sampler_chain_add(raw, greedy);
            } else {
                auto * top_p = llama_sampler_init_top_p(config->top_p, 1);
                auto * temp = llama_sampler_init_temp(config->temperature);
                auto * dist = llama_sampler_init_dist(config->seed);
                if (!top_p || !temp || !dist) {
                    llama_sampler_free(top_p);
                    llama_sampler_free(temp);
                    llama_sampler_free(dist);
                    llama_sampler_free(raw);
                    return CUSCO_NOMEM;
                }
                llama_sampler_chain_add(raw, top_p);
                llama_sampler_chain_add(raw, temp);
                llama_sampler_chain_add(raw, dist);
            }
        }
    }
    if (!is_mock(executor) && !raw) {
        return CUSCO_NOMEM;
    }
    auto * sampler = new (std::nothrow) cusco_sampler{executor, raw};
    if (!sampler) {
        llama_sampler_free(raw);
        return CUSCO_NOMEM;
    }
    *out = sampler;
    return CUSCO_OK;
} catch (...) {
    return CUSCO_BACKEND;
}

void cusco_sampler_free(cusco_sampler * sampler) {
    if (sampler) {
        if (sampler->raw) {
            llama_sampler_free(sampler->raw);
        }
        delete sampler;
    }
}

cusco_status cusco_sampler_sample(
    cusco_sampler * sampler,
    const float * logits,
    size_t logits_len,
    int32_t * token) try {
    if (!sampler || !logits || logits_len == 0 || !token) {
        return CUSCO_INVALID;
    }
    if (is_mock(sampler->owner)) {
        size_t selected = 0;
        for (size_t i = 1; i < logits_len; ++i) {
            if (logits[i] > logits[selected]) {
                selected = i;
            }
        }
        *token = static_cast<int32_t>(selected);
    } else {
        const int32_t vocab_size = llama_vocab_n_tokens(sampler->owner->vocab);
        if (vocab_size <= 0 || logits_len != static_cast<size_t>(vocab_size)) {
            return CUSCO_INVALID;
        }
        std::vector<llama_token_data> candidates;
        candidates.reserve(logits_len);
        for (size_t i = 0; i < logits_len; ++i) {
            candidates.push_back(
                llama_token_data{static_cast<llama_token>(i), logits[i], 0.0F});
        }
        llama_token_data_array array{
            candidates.data(), candidates.size(), -1, false};
        llama_sampler_apply(sampler->raw, &array);
        if (array.selected < 0 ||
            static_cast<size_t>(array.selected) >= array.size) {
            return CUSCO_BACKEND;
        }
        *token = array.data[array.selected].id;
        llama_sampler_accept(sampler->raw, *token);
    }
    return CUSCO_OK;
} catch (...) {
    return CUSCO_BACKEND;
}

static cusco_status read_decode_result(cusco_executor * executor, cusco_decode_result * out) {
    if (!executor->resident) llama_synchronize(executor->ctx);
    const float * logits = llama_get_logits_ith(executor->ctx, -1);
    const int32_t vocabulary = llama_vocab_n_tokens(executor->vocab);
    if (!logits || vocabulary <= 0) {
        return CUSCO_BACKEND;
    }
    executor->logits.assign(logits, logits + vocabulary);
    const auto best = std::max_element(executor->logits.begin(), executor->logits.end());
    *out = {executor->logits.data(), executor->logits.size(),
        static_cast<int32_t>(best - executor->logits.begin())};
    return CUSCO_OK;
}

#if defined(CUSCO_RESIDENT_KV_BRANCHES) && CUSCO_RESIDENT_KV_BRANCHES
static constexpr size_t resident_page_count(size_t rows) {
    return rows / resident_page_rows + (rows % resident_page_rows != 0);
}

static constexpr size_t resident_append_room(
    const size_t * references, const cusco_page_segment * tail, size_t position) {
    // A shared tail is sealed while another path references it. Interior
    // segments stay sealed by the logical start of their successor.
    if (!tail || references[tail->page] != 1) return 0;
    return resident_page_rows - (position - tail->start);
}

static constexpr size_t resident_pages_needed(
    const size_t * references, const cusco_page_segment * tail, size_t position, size_t count) {
    return resident_page_count(count - std::min(count, resident_append_room(references, tail, position)));
}

static constexpr size_t resident_release_pages(
    size_t * references, const cusco_page_segment * path, size_t size) {
    size_t freed = 0;
    for (size_t i = 0; i < size; ++i) {
        freed += --references[path[i].page] == 0;
    }
    return freed;
}

static_assert([] {
    const cusco_page_segment tail{0, 64};
    const cusco_page_segment idle[] = {{0, 64}, {1, 80}};
    size_t refs[] = {3, 2}; // active tail; an idle path and its ancestor share both pages
    size_t free = 0;
    if (resident_pages_needed(refs, &tail, 80, 48) != 1) return false;
    free += resident_release_pages(refs, idle, 2);
    if (free != 0 || resident_pages_needed(refs, &tail, 80, 48) != 1) return false;
    free += resident_release_pages(refs, idle, 2);
    // Now the active tail is exclusive and the other page is free.
    return free == 1 && resident_pages_needed(refs, &tail, 80, 48) == 0
        && resident_pages_needed(refs, &tail, 80, 112) == free
        && resident_pages_needed(refs, &tail, 80, 113) > free;
}());

static cusco_status decode_resident_batch(
    cusco_executor * executor, std::vector<cusco_page_segment> & path, size_t position,
    llama_batch batch) {
    auto & pool = *executor->resident;
    const size_t end = position + batch.n_tokens;
    const auto * tail = path.empty() ? nullptr : &path.back();
    const size_t first_new = position + resident_append_room(pool.references.data(), tail, position);
    // The request preflight reserves path capacity before any append. On
    // failure, only rows outside the committed prefix may have been written;
    // the next bind rebuilds visibility from that prefix.
    struct append_transaction {
        resident_kv & pool;
        std::vector<cusco_page_segment> & path;
        size_t old_size;
        bool committed = false;
        ~append_transaction() {
            if (committed) return;
            while (path.size() > old_size) {
                pool.release(path.back().page);
                path.pop_back();
            }
        }
    } transaction{pool, path, path.size()};
    for (size_t start = first_new; start < end; start += resident_page_rows) {
        path.push_back({pool.acquire(), static_cast<uint32_t>(start)});
    }

    if (cusco_paging_bind(executor->ctx, path.data(), path.size(), position, batch.n_tokens) != 0) {
        return CUSCO_BACKEND;
    }
    const int result = llama_decode(executor->ctx, batch);
    llama_synchronize(executor->ctx);
    if (result != 0) return result == 2 ? CUSCO_CANCELLED : CUSCO_BACKEND;
    pool.stats.peak_pages = std::max(pool.stats.peak_pages, pool.stats.used_pages);
    transaction.committed = true;
    ++pool.stats.mapped_decodes;
    return CUSCO_OK;
}
#endif

cusco_status cusco_executor_plan_resident_eviction(
    const cusco_executor * executor, size_t count,
    const cusco_representation * const * candidates, size_t candidate_count, size_t * evict) try {
    if (!executor || !evict || count == 0 || (candidate_count != 0 && !candidates)) {
        return CUSCO_INVALID;
    }
#if defined(CUSCO_RESIDENT_KV_BRANCHES) && CUSCO_RESIDENT_KV_BRANCHES
    if (const auto * pool = executor->resident.get()) {
        const auto & active = pool->paths.at(executor->active_mapping);
        const auto position = executor->positions.at(executor->active_mapping);
        const size_t capacity = llama_n_ctx_seq(executor->ctx);
        if (position > capacity || count > capacity - position) return CUSCO_CONTEXT_LIMIT;
        const auto * tail = active.empty() ? nullptr : &active.back();
        size_t free = pool->free_pages.size();
        if (resident_pages_needed(pool->references.data(), tail, position, count) <= free) {
            *evict = 0;
            return CUSCO_OK;
        }
        if (candidate_count == 0) return CUSCO_RESIDENT_POOL_FULL;
        auto references = pool->references;
        std::unordered_set<uint32_t> removed;
        for (size_t i = 0; i < candidate_count; ++i) {
            const auto * candidate = candidates[i];
            if (!candidate || candidate->owner != executor) return CUSCO_INVALID;
            const auto mapping = candidate->mapping;
            if (mapping == executor->active_mapping
                || !cusco_representation_is_unique(candidate)
                || !removed.insert(mapping).second) return CUSCO_INVALID;
            const auto & path = pool->paths.at(mapping);
            free += resident_release_pages(references.data(), path.data(), path.size());
            if (resident_pages_needed(references.data(), tail, position, count) <= free) {
                *evict = i + 1;
                return CUSCO_OK;
            }
        }
        return CUSCO_RESIDENT_POOL_FULL;
    }
#endif
    return CUSCO_INCOMPATIBLE;
} catch (const std::bad_alloc &) {
    return CUSCO_NOMEM;
} catch (...) {
    return CUSCO_BACKEND;
}

cusco_status cusco_executor_decode(
    cusco_executor * executor,
    const int32_t * tokens,
    size_t count,
    cusco_decode_result * out) try {
    if (!executor || !tokens || count == 0 || !out) {
        return CUSCO_INVALID;
    }
    if (executor->cancel.exchange(false)) {
        return CUSCO_CANCELLED;
    }
    if (is_mock(executor)) {
        executor->mock_state.insert(executor->mock_state.end(), tokens, tokens + count);
        executor->mock_mappings[executor->active_mapping] = executor->mock_state;
        executor->positions[executor->active_mapping] = executor->mock_state.size();
        const uint64_t hash = hash_bytes(
            reinterpret_cast<const uint8_t *>(executor->mock_state.data()),
            executor->mock_state.size() * sizeof(int32_t));
        executor->logits.resize(8);
        size_t token = 0;
        for (size_t i = 0; i < executor->logits.size(); ++i) {
            executor->logits[i] = static_cast<float>((hash >> (i * 8)) & 255) / 255.0f;
            if (executor->logits[i] > executor->logits[token]) {
                token = i;
            }
        }
        *out = {executor->logits.data(), executor->logits.size(), static_cast<int32_t>(token)};
        return CUSCO_OK;
    }

    const size_t capacity = llama_n_ctx_seq(executor->ctx);
    auto & position = executor->positions.at(executor->active_mapping);
    if (position > capacity || count > capacity - position) {
        return CUSCO_CONTEXT_LIMIT;
    }
#if defined(CUSCO_RESIDENT_KV_BRANCHES) && CUSCO_RESIDENT_KV_BRANCHES
    std::vector<cusco_page_segment> * resident_path = nullptr;
    if (auto * pool = executor->resident.get()) {
        reclaim_unreferenced_representations(executor);
        resident_path = &pool->paths.at(executor->active_mapping);
        const auto * tail = resident_path->empty() ? nullptr : &resident_path->back();
        const size_t new_pages = resident_pages_needed(pool->references.data(), tail, position, count);
        if (new_pages > pool->free_pages.size()) return CUSCO_RESIDENT_POOL_FULL;
        resident_path->reserve(resident_path->size() + new_pages);
    }
#endif
    // llama may pad the window beyond the configured logical batch size.
    // Reuse one batch and request logits only for the final input token.
    const size_t native_batch = executor->resident
        ? std::min(llama_n_batch(executor->ctx), llama_n_ubatch(executor->ctx))
        : llama_n_batch(executor->ctx);
    const size_t batch_size = std::min({count, native_batch, size_t(std::numeric_limits<int32_t>::max())});
    if (batch_size == 0) {
        return CUSCO_BACKEND;
    }
    const int32_t sequence = executor->block_table.at(executor->active_mapping);
    auto batch = llama_batch_init(static_cast<int32_t>(batch_size), 0, 1);
    struct batch_guard {
        llama_batch & batch;
        ~batch_guard() { llama_batch_free(batch); }
    } guard{batch};
    for (size_t offset = 0; offset < count;) {
        if (executor->cancel.exchange(false)) {
            return CUSCO_CANCELLED;
        }
        const size_t chunk = std::min(batch_size, count - offset);
        batch.n_tokens = static_cast<int32_t>(chunk);
        for (size_t i = 0; i < chunk; ++i) {
            batch.token[i] = tokens[offset + i];
            batch.pos[i] = static_cast<llama_pos>(position + i);
            batch.n_seq_id[i] = 1;
            batch.seq_id[i][0] = sequence;
            batch.logits[i] = offset + i + 1 == count;
        }
#if defined(CUSCO_RESIDENT_KV_BRANCHES) && CUSCO_RESIDENT_KV_BRANCHES
        if (resident_path) {
            const auto status = decode_resident_batch(executor, *resident_path, position, batch);
            if (status != CUSCO_OK) return status;
            position += chunk;
            offset += chunk;
            continue;
        }
#endif
        const int result = llama_decode(executor->ctx, batch);
        if (result == 2) {
            return CUSCO_CANCELLED;
        }
        if (result != 0) {
            return CUSCO_BACKEND;
        }
        position += chunk;
        offset += chunk;
    }
    return read_decode_result(executor, out);
} catch (const std::bad_alloc &) {
    return CUSCO_NOMEM;
} catch (...) {
    return CUSCO_BACKEND;
}

// Pinned mtmd exposes a boolean, not a device: it tries MTMD_BACKEND_DEVICE,
// then the first discrete GPU, then the first integrated GPU. Enable it only
// if all possible GPU choices stay on the intended device.
static bool projector_can_use_gpu(ggml_backend_dev_t selected) {
    if (!selected) {
        // No explicit placement: avoid guessing when multiple GPUs are visible.
        for (size_t i = 0, count = ggml_backend_dev_count(); i < count; ++i) {
            const auto device = ggml_backend_dev_get(i);
            if (is_gpu(device)) {
                if (selected) {
                    return false;
                }
                selected = device;
            }
        }
        if (!selected) {
            return false;
        }
    }
    ggml_backend_dev_props props{};
    ggml_backend_dev_get_props(selected, &props);
    const auto capability = cuda_capability(selected, props.device_id);
    if (capability.cuda &&
        (capability.major < 6 || (capability.major == 6 && capability.minor < 1))) {
        return false;
    }
    if (const char * name = std::getenv("MTMD_BACKEND_DEVICE")) {
        if (ggml_backend_dev_by_name(name) != selected) {
            return false;
        }
    }
    const auto discrete = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    const auto integrated = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_IGPU);
    return (discrete ? discrete : integrated) == selected &&
        (!integrated || integrated == selected);
}

// Only an empty active sequence can enter evaluation; a failure can therefore
// discard partial KV/recurrent state without copying any prior state.
struct vision_prefill_guard {
    llama_context * ctx;
    bool committed = false;
    ~vision_prefill_guard() {
        if (!committed) {
            llama_synchronize(ctx);
            llama_memory_clear(llama_get_memory(ctx), false);
        }
    }
};

cusco_status cusco_executor_prefill_images(
    cusco_executor * executor, const char * projector, const char * prompt, size_t prompt_len,
    const cusco_rgb_image * images, size_t image_count, size_t max_output_tokens,
    size_t context_limit, cusco_decode_result * out, size_t * prompt_tokens,
    size_t * image_tokens, bool prefer_gpu) try {
    if (!executor || !projector || !prompt || !images || image_count == 0
        || !out || !prompt_tokens || !image_tokens || is_mock(executor)) {
        return CUSCO_INVALID;
    }
    if (executor->resident) return CUSCO_INCOMPATIBLE;
    const auto cancelled = [&] { return executor->cancel.exchange(false); };
    if (cancelled()) {
        return CUSCO_CANCELLED;
    }
    auto & position = executor->positions.at(executor->active_mapping);
    const auto sequence = executor->block_table.at(executor->active_mapping);
    const auto memory = llama_get_memory(executor->ctx);
    if (!memory || position != 0 || llama_memory_seq_pos_max(memory, sequence) >= 0) {
        return CUSCO_INVALID;
    }
    constexpr char marker[] = "<__cusco_image__>";
    const std::string_view text(prompt, prompt_len);
    size_t markers = 0;
    for (size_t at = text.find(marker); at != text.npos; at = text.find(marker, at + sizeof(marker) - 1)) {
        ++markers;
    }
    if (markers != image_count) {
        return CUSCO_INVALID;
    }
    for (size_t i = 0; i < image_count; ++i) {
        const auto & image = images[i];
        if (!image.pixels || image.width == 0 || image.height == 0
            || image.width > std::numeric_limits<int32_t>::max()
            || image.height > std::numeric_limits<int32_t>::max()
            || std::numeric_limits<size_t>::max() / 3 / image.width < image.height
            || size_t(image.width) * image.height * 3 != image.pixels_len) {
            return CUSCO_INVALID;
        }
    }
    const size_t capacity = std::min({context_limit, size_t(llama_n_ctx_seq(executor->ctx)),
        size_t(std::numeric_limits<llama_pos>::max())});
    if (max_output_tokens >= capacity) {
        return CUSCO_CONTEXT_LIMIT;
    }
    const size_t budget = capacity - max_output_tokens;

    // Request-scoped projector, independent of text-model placement.
    auto params = mtmd_context_params_default();
    params.media_marker = marker;
    params.use_gpu = prefer_gpu && projector_can_use_gpu(executor->shared->selected);
    params.warmup = false;
    params.print_timings = false;
    params.n_threads = llama_n_threads_batch(executor->ctx);
    params.progress_callback = [](float, void * user_data) {
        return !static_cast<cusco_executor *>(user_data)->cancel.load();
    };
    params.progress_callback_user_data = executor;
    // mtmd borrows only const text-model metadata and vocabulary. The
    // projector and its scheduler are private to this request.
    std::unique_ptr<mtmd_context, decltype(&mtmd_free)> vision(
        mtmd_init_from_file(projector, executor->model, params), mtmd_free);
    if (cancelled()) {
        return CUSCO_CANCELLED;
    }
    if (!vision && params.use_gpu) {
        params.use_gpu = false;
        vision.reset(mtmd_init_from_file(projector, executor->model, params));
        if (cancelled()) {
            return CUSCO_CANCELLED;
        }
    }
    if (!vision || !mtmd_support_vision(vision.get())) {
        return CUSCO_BACKEND;
    }

    std::unique_ptr<mtmd_input_chunks, decltype(&mtmd_input_chunks_free)> chunks(
        mtmd_input_chunks_init(), mtmd_input_chunks_free);
    {
        using bitmap_ptr = std::unique_ptr<mtmd_bitmap, decltype(&mtmd_bitmap_free)>;
        std::vector<bitmap_ptr> bitmaps;
        std::vector<const mtmd_bitmap *> inputs;
        bitmaps.reserve(image_count);
        inputs.reserve(image_count);
        for (size_t i = 0; i < image_count; ++i) {
            if (cancelled()) {
                return CUSCO_CANCELLED;
            }
            const auto & image = images[i];
            bitmaps.emplace_back(mtmd_bitmap_init(image.width, image.height, image.pixels), mtmd_bitmap_free);
            inputs.push_back(bitmaps.back().get());
        }
        const mtmd_input_text input{
            prompt, prompt_len, llama_vocab_get_add_bos(executor->vocab), true};
        const int ret = mtmd_tokenize(vision.get(), chunks.get(), &input, inputs.data(), inputs.size());
        if (cancelled()) {
            return CUSCO_CANCELLED;
        }
        if (ret != 0) {
            return CUSCO_BACKEND;
        }
    }

    const size_t count = mtmd_input_chunks_size(chunks.get());
    const auto batch_size = static_cast<int32_t>(std::min(512u, llama_n_batch(executor->ctx)));
    if (batch_size == 0) {
        return CUSCO_BACKEND;
    }
    size_t total_tokens = 0;
    size_t media_tokens = 0;
    size_t total_positions = 0;
    for (size_t i = 0; i < count; ++i) {
        const auto * chunk = mtmd_input_chunks_get(chunks.get(), i);
        const size_t tokens = mtmd_input_chunk_get_n_tokens(chunk);
        const llama_pos positions = mtmd_input_chunk_get_n_pos(chunk);
        if (positions < 0 || tokens > budget - total_tokens || size_t(positions) > budget - total_positions) {
            return CUSCO_CONTEXT_LIMIT;
        }
        total_tokens += tokens;
        total_positions += positions;
        const auto type = mtmd_input_chunk_get_type(chunk);
        if (type == MTMD_INPUT_CHUNK_TYPE_IMAGE) {
            // Non-causal vision attention requires an entire image per physical batch.
            if (mtmd_decode_use_non_causal(vision.get(), chunk)
                && tokens > std::min(size_t(batch_size), size_t(llama_n_ubatch(executor->ctx)))) {
                return CUSCO_CONTEXT_LIMIT;
            }
            media_tokens += tokens;
        } else if (type != MTMD_INPUT_CHUNK_TYPE_TEXT) {
            return CUSCO_INVALID;
        }
    }
    // The mtmd image decoder does not produce logits.
    // A rendered generation prompt supplies this suffix (or the model's image end does).
    if (media_tokens == 0 || count == 0) {
        return CUSCO_INVALID;
    }
    const auto * tail = mtmd_input_chunks_get(chunks.get(), count - 1);
    if (mtmd_input_chunk_get_type(tail) != MTMD_INPUT_CHUNK_TYPE_TEXT
        || mtmd_input_chunk_get_n_tokens(tail) == 0) {
        return CUSCO_INVALID;
    }

    vision_prefill_guard transaction{executor->ctx};
    struct text_batch {
        llama_batch batch;
        ~text_batch() { llama_batch_free(batch); }
    } text_tokens{llama_batch_init(batch_size, 0, 1)};
    llama_pos next = 0;
    for (size_t i = 0; i < count; ++i) {
        if (cancelled()) {
            return CUSCO_CANCELLED;
        }
        const auto * chunk = mtmd_input_chunks_get(chunks.get(), i);
        if (mtmd_input_chunk_get_type(chunk) == MTMD_INPUT_CHUNK_TYPE_TEXT) {
            size_t count_tokens = 0;
            const auto * tokens = mtmd_input_chunk_get_tokens_text(chunk, &count_tokens);
            auto & batch = text_tokens.batch;
            for (size_t offset = 0; offset < count_tokens;) {
                batch.n_tokens = static_cast<int32_t>(std::min(size_t(batch_size), count_tokens - offset));
                for (int32_t j = 0; j < batch.n_tokens; ++j) {
                    batch.token[j] = tokens[offset++];
                    batch.pos[j] = next++;
                    batch.n_seq_id[j] = 1;
                    batch.seq_id[j][0] = sequence;
                    batch.logits[j] = i + 1 == count && offset == count_tokens;
                }
                const int ret = llama_decode(executor->ctx, batch);
                if (cancelled() || ret == 2) {
                    return CUSCO_CANCELLED;
                }
                if (ret != 0) {
                    return CUSCO_BACKEND;
                }
            }
        } else {
            const int encoded = mtmd_encode_chunk(vision.get(), chunk);
            if (cancelled()) {
                return CUSCO_CANCELLED;
            }
            if (encoded != 0) {
                return CUSCO_BACKEND;
            }
            const int ret = mtmd_helper_decode_image_chunk(
                vision.get(), executor->ctx, chunk, mtmd_get_output_embd(vision.get()),
                next, sequence, batch_size, &next,
                [](llama_batch, void * data) {
                    return static_cast<cusco_executor *>(data)->cancel.load() ? 2 : 0;
                }, executor);
            if (cancelled() || ret == 2) {
                return CUSCO_CANCELLED;
            }
            if (ret != 0) {
                return CUSCO_BACKEND;
            }
        }
    }
    if (next < 0 || size_t(next) != total_positions) {
        return CUSCO_BACKEND;
    }
    const auto result = read_decode_result(executor, out);
    if (cancelled()) {
        return CUSCO_CANCELLED;
    }
    if (result != CUSCO_OK) {
        return result;
    }
    position = total_positions;
    *prompt_tokens = total_tokens;
    *image_tokens = media_tokens;
    transaction.committed = true;
    return CUSCO_OK;
} catch (const std::bad_alloc &) {
    return CUSCO_NOMEM;
} catch (...) {
    return CUSCO_BACKEND;
}

cusco_status cusco_executor_capture(
    cusco_executor * executor,
    cusco_checkpoint ** out) try {
    if (!executor || !out) {
        return CUSCO_INVALID;
    }
    *out = nullptr;
    if (executor->resident) return CUSCO_INCOMPATIBLE;
    auto checkpoint = std::make_unique<cusco_checkpoint>();
    checkpoint->model_identity = executor->model_identity;
    checkpoint->position = executor->positions.at(executor->active_mapping);
    if (is_mock(executor)) {
        checkpoint->bytes.resize(executor->mock_state.size() * sizeof(int32_t));
        memcpy(
            checkpoint->bytes.data(),
            executor->mock_state.data(),
            checkpoint->bytes.size());
    } else {
        checkpoint->bytes.resize(llama_state_get_size(executor->ctx));
        const size_t written = llama_state_get_data(
            executor->ctx, checkpoint->bytes.data(), checkpoint->bytes.size());
        if (written == 0) {
            return CUSCO_BACKEND;
        }
        checkpoint->bytes.resize(written);
    }
    *out = checkpoint.release();
    return CUSCO_OK;
} catch (const std::bad_alloc &) {
    return CUSCO_NOMEM;
} catch (...) {
    return CUSCO_BACKEND;
}

void cusco_checkpoint_free(cusco_checkpoint * checkpoint) {
    delete checkpoint;
}

size_t cusco_checkpoint_size(const cusco_checkpoint * checkpoint) {
    return checkpoint ? checkpoint->bytes.size() : 0;
}

uint64_t cusco_checkpoint_checksum(const cusco_checkpoint * checkpoint) {
    return checkpoint ? hash_bytes(checkpoint->bytes.data(), checkpoint->bytes.size()) : 0;
}

cusco_status cusco_executor_prepare_restore(
    cusco_executor * executor,
    const cusco_checkpoint * checkpoint,
    uint64_t checksum,
    cusco_prepared_restore ** out) try {
    if (!executor || !checkpoint || !out) {
        return CUSCO_INVALID;
    }
    *out = nullptr;
    if (executor->resident) return CUSCO_INCOMPATIBLE;
    if (checkpoint->model_identity != executor->model_identity
        || cusco_checkpoint_checksum(checkpoint) != checksum) {
        return CUSCO_INCOMPATIBLE;
    }
    auto prepared = std::make_unique<cusco_prepared_restore>();
    prepared->bytes = checkpoint->bytes;
    prepared->model_identity = checkpoint->model_identity;
    prepared->position = checkpoint->position;
    *out = prepared.release();
    return CUSCO_OK;
} catch (const std::bad_alloc &) {
    return CUSCO_NOMEM;
} catch (...) {
    return CUSCO_BACKEND;
}

void cusco_prepared_restore_free(cusco_prepared_restore * prepared) {
    delete prepared;
}

cusco_status cusco_executor_commit_restore(
    cusco_executor * executor,
    cusco_prepared_restore * prepared_raw) try {
    std::unique_ptr<cusco_prepared_restore> prepared(prepared_raw);
    if (!executor || !prepared) {
        return CUSCO_INVALID;
    }
    if (executor->resident) return CUSCO_INCOMPATIBLE;
    if (prepared->model_identity != executor->model_identity) {
        return CUSCO_INCOMPATIBLE;
    }
    if (is_mock(executor)) {
        std::vector<int32_t> replacement(prepared->bytes.size() / sizeof(int32_t));
        memcpy(replacement.data(), prepared->bytes.data(), prepared->bytes.size());
        executor->mock_state.swap(replacement);
        executor->positions[executor->active_mapping] = prepared->position;
        return CUSCO_OK;
    }

    std::vector<uint8_t> prior(llama_state_get_size(executor->ctx));
    const size_t prior_size = llama_state_get_data(
        executor->ctx, prior.data(), prior.size());
    if (prior_size == 0) {
        return CUSCO_BACKEND;
    }
    prior.resize(prior_size);

    const size_t restored = llama_state_set_data(
        executor->ctx, prepared->bytes.data(), prepared->bytes.size());
    if (restored == prepared->bytes.size()) {
        executor->positions[executor->active_mapping] = prepared->position;
        return CUSCO_OK;
    }

    const size_t rolled_back = llama_state_set_data(
        executor->ctx, prior.data(), prior.size());
    return rolled_back == prior.size() ? CUSCO_BACKEND : CUSCO_ROLLBACK_FAILED;
} catch (const std::bad_alloc &) {
    return CUSCO_NOMEM;
} catch (...) {
    return CUSCO_BACKEND;
}

static void erase_mapping_storage(cusco_executor * executor, uint32_t mapping) {
    if (executor->resident) executor->resident->erase(mapping);
    executor->published_mappings.erase(mapping);
    executor->block_table.erase(mapping);
    executor->positions.erase(mapping);
    executor->mock_mappings.erase(mapping);
}

static void rollback_mapping(cusco_prepared_mapping * prepared) {
    erase_mapping_storage(prepared->owner, prepared->mapping);
    delete prepared;
}

static bool valid_representation(
    const cusco_executor * executor, const cusco_representation * representation) {
    return executor && representation && representation->owner == executor
        && executor->published_mappings.count(representation->mapping) != 0
        && executor->representations.at(representation->mapping) == representation;
}

static void reclaim_representation(
    cusco_executor * executor, cusco_representation * representation) {
    const uint32_t mapping = representation->mapping;
    erase_mapping_storage(executor, mapping);
    executor->representations.erase(mapping);
    representation->owner = nullptr;
    delete representation;
}

static void reclaim_unreferenced_representations(cusco_executor * executor) {
    if (!executor->mappings_dirty.load(std::memory_order_relaxed)) return;
    if (!executor->mappings_dirty.exchange(false, std::memory_order_acq_rel)) return;
    for (auto it = executor->resident_forks.begin(); it != executor->resident_forks.end();) {
        const auto current = it++;
        if (current->second.load(std::memory_order_acquire)) {
            executor->resident->erase(current->first);
            executor->resident_forks.erase(current);
        }
    }
    for (auto it = executor->representations.begin(); it != executor->representations.end();) {
        const auto [mapping, representation] = *it++;
        if (mapping != executor->active_mapping
            && representation->references.load(std::memory_order_acquire) == 0) {
            reclaim_representation(executor, representation);
        }
    }
}

static bool snapshot_active_sequence(
    cusco_executor * executor, std::vector<uint8_t> & state) {
    const size_t required = llama_state_seq_get_size(executor->ctx, 0);
    state.resize(required);
    if (required == 0) {
        return true;
    }
    const size_t copied =
        llama_state_seq_get_data(executor->ctx, state.data(), state.size(), 0);
    if (copied != required) {
        state.clear();
        return false;
    }
    return true;
}

cusco_status cusco_executor_active_representation(
    cusco_executor * executor, cusco_representation ** out) {
    if (!executor || !out) {
        return CUSCO_INVALID;
    }
    auto * representation = executor->representations.at(executor->active_mapping);
    cusco_representation_retain(representation);
    *out = representation;
    return CUSCO_OK;
}

void cusco_representation_retain(cusco_representation * representation) {
    if (representation && representation->owner) {
        representation->references.fetch_add(1, std::memory_order_relaxed);
    }
}

void cusco_representation_release(cusco_representation * representation) {
    if (!representation) return;
    auto * owner = representation->owner;
    if (owner && representation->references.fetch_sub(1, std::memory_order_acq_rel) == 1) {
        // Retain only the owner pointer: the last decrement can let a
        // concurrent sweep destroy the representation immediately.
        owner->mappings_dirty.exchange(true, std::memory_order_acq_rel);
    }
}

bool cusco_representation_is_unique(const cusco_representation * representation) {
    return representation && representation->references.load(std::memory_order_acquire) == 1;
}

uint64_t cusco_representation_identity(const cusco_representation * representation) {
    return representation ? representation->identity : 0;
}

cusco_status cusco_representation_describe(
    const cusco_representation * representation,
    cusco_representation_descriptor * out) {
    if (!representation || !representation->owner || !out) {
        return CUSCO_INVALID;
    }
    auto * executor = representation->owner;
    const size_t position = executor->positions.at(representation->mapping);
    size_t bytes;
    if (executor->resident) {
        bytes = 0;
    } else if (is_mock(executor)) {
        bytes = (representation->mapping == executor->active_mapping
            ? executor->mock_state.size()
            : executor->mock_mappings.at(representation->mapping).size()) * sizeof(int32_t);
    } else if (representation->mapping == executor->active_mapping) {
        bytes = llama_state_seq_get_size(executor->ctx, 0);
    } else {
        bytes = representation->state.size();
    }
    *out = {representation->identity, model_component_mask(executor), 0, position, bytes,
        representation->completion_fence};
    return CUSCO_OK;
}

cusco_status cusco_executor_prepare_mapping_fork(
    cusco_executor * executor,
    const cusco_representation * source,
    cusco_prepared_mapping ** out) try {
    if (!executor) return CUSCO_INVALID;
    reclaim_unreferenced_representations(executor);
    if (!valid_representation(executor, source) || !out) {
        return CUSCO_INVALID;
    }
    *out = nullptr;
    const uint32_t source_mapping = source->mapping;
    if (executor->next_mapping == 0) return CUSCO_BACKEND;
    const uint32_t mapping = executor->next_mapping++;
    auto prepared = std::unique_ptr<cusco_prepared_mapping>(new cusco_prepared_mapping{
        executor, mapping, executor->positions.at(source_mapping), nullptr, {}, {}});
    if (auto * pool = executor->resident.get()) {
        auto pending = executor->resident_forks.try_emplace(mapping, false).first;
        try {
            const auto & path = pool->paths.emplace(mapping, pool->paths.at(source_mapping)).first->second;
            for (const auto & segment : path) pool->retain(segment.page);
        } catch (...) {
            executor->resident_forks.erase(pending);
            throw;
        }
        prepared->resident_abandoned = &pending->second;
    } else if (is_mock(executor)) {
        const auto & state = source_mapping == executor->active_mapping
            ? executor->mock_state : executor->mock_mappings.at(source_mapping);
        prepared->mock_state = state;
        executor->mapping_fork_bytes_copied += state.size() * sizeof(int32_t);
    } else {
        if (source_mapping == executor->active_mapping) {
            if (!snapshot_active_sequence(executor, prepared->state)) {
                return CUSCO_BACKEND;
            }
        } else {
            prepared->state = source->state;
        }
        executor->mapping_fork_bytes_copied += prepared->state.size();
    }
    *out = prepared.release();
    return CUSCO_OK;
} catch (const std::bad_alloc &) {
    return CUSCO_NOMEM;
} catch (...) {
    return CUSCO_BACKEND;
}

void cusco_prepared_mapping_free(cusco_prepared_mapping * prepared) {
    std::unique_ptr<cusco_prepared_mapping> owned(prepared);
    if (!prepared || !prepared->resident_abandoned) return;
    // Publishing this flag permits the executor to erase its node immediately.
    // Do not access the node again, and leave all pool mutation to the executor.
    auto * owner = prepared->owner;
    prepared->resident_abandoned->store(true, std::memory_order_release);
    owner->mappings_dirty.exchange(true, std::memory_order_acq_rel);
}

cusco_status cusco_executor_commit_mapping(
    cusco_executor * executor,
    cusco_prepared_mapping * prepared_raw,
    cusco_representation ** out) try {
    std::unique_ptr<cusco_prepared_mapping, decltype(&cusco_prepared_mapping_free)>
        owned(prepared_raw, cusco_prepared_mapping_free);
    if (!executor || !owned || !out || owned->owner != executor) return CUSCO_INVALID;
    *out = nullptr;
    const uint32_t mapping = owned->mapping;
    if (owned->resident_abandoned) {
        owned->resident_abandoned = nullptr;
        executor->resident_forks.erase(mapping);
    }
    std::unique_ptr<cusco_prepared_mapping, decltype(&rollback_mapping)>
        prepared(owned.release(), rollback_mapping);
    executor->block_table.emplace(mapping, 0);
    executor->positions.emplace(mapping, prepared->position);
    if (is_mock(executor)) executor->mock_mappings.emplace(mapping, std::move(prepared->mock_state));
    const uint64_t identity = ++executor->mapping_epoch;
    auto representation = std::unique_ptr<cusco_representation>(
        new cusco_representation{executor, prepared->mapping, identity, 1,
            ++executor->completion_fence, std::move(prepared->state)});
    executor->published_mappings.insert(prepared->mapping);
    executor->representations.emplace(prepared->mapping, representation.get());
    delete prepared.release(); // Published state now owns the mapping storage.
    *out = representation.release();
    return CUSCO_OK;
} catch (const std::bad_alloc &) {
    return CUSCO_NOMEM;
} catch (...) {
    return CUSCO_BACKEND;
}

cusco_status cusco_executor_activate_mapping(
    cusco_executor * executor, const cusco_representation * representation) try {
    if (!valid_representation(executor, representation)) {
        return CUSCO_INVALID;
    }
    const uint32_t mapping = representation->mapping;
    if (mapping == executor->active_mapping) {
        return CUSCO_OK;
    }
    const uint32_t previous = executor->active_mapping;
    const auto previous_it = executor->representations.find(previous);
    if (previous_it == executor->representations.end()) {
        return CUSCO_BACKEND;
    }
    auto * previous_representation = previous_it->second;
    if (is_mock(executor)) {
        executor->mock_mappings[previous] = executor->mock_state;
        executor->mock_state = executor->mock_mappings.at(mapping);
        executor->mock_mappings.erase(mapping);
    } else if (!executor->resident) {
        std::vector<uint8_t> prior;
        if (!snapshot_active_sequence(executor, prior)) {
            return CUSCO_BACKEND;
        }
        llama_memory_seq_rm(llama_get_memory(executor->ctx), 0, -1, -1);
        const auto & target = representation->state;
        if (!target.empty()
            && llama_state_seq_set_data(executor->ctx, target.data(), target.size(), 0)
                != target.size()) {
            llama_memory_seq_rm(llama_get_memory(executor->ctx), 0, -1, -1);
            const bool rolled_back = prior.empty()
                || llama_state_seq_set_data(
                    executor->ctx, prior.data(), prior.size(), 0) == prior.size();
            return rolled_back ? CUSCO_BACKEND : CUSCO_ROLLBACK_FAILED;
        }
        representation->state.clear();
        representation->state.shrink_to_fit();
        previous_representation->state = std::move(prior);
    }
    // Resident activation selects the path for the next decode; it never
    // reads or rewrites physical KV. The one-shot native bind occurs on append.
    executor->active_mapping = mapping;
    executor->reference_switches++;
    auto * prior = previous_representation;
    if ((previous != 0 || executor->resident)
        && prior->references.load(std::memory_order_acquire) == 0) {
        reclaim_representation(executor, prior);
    }
    return CUSCO_OK;
} catch (const std::bad_alloc &) {
    return CUSCO_NOMEM;
} catch (...) {
    return CUSCO_BACKEND;
}

size_t cusco_executor_mapping_state_size(
    cusco_executor * executor, const cusco_representation * representation) {
    if (!valid_representation(executor, representation)) {
        return 0;
    }
    if (executor->resident) return 0;
    if (is_mock(executor)) {
        const auto & state = representation->mapping == executor->active_mapping
            ? executor->mock_state : executor->mock_mappings.at(representation->mapping);
        return state.size() * sizeof(int32_t);
    }
    return representation->mapping == executor->active_mapping
        ? llama_state_seq_get_size(executor->ctx, 0)
        : representation->state.size();
}

cusco_status cusco_executor_export_mapping(
    cusco_executor * executor, const cusco_representation * representation,
    uint8_t * buffer, size_t capacity, size_t * written, size_t * position) try {
    if (!valid_representation(executor, representation) || !written || !position) {
        return CUSCO_INVALID;
    }
    if (executor->resident) return CUSCO_INCOMPATIBLE;
    const size_t required = cusco_executor_mapping_state_size(executor, representation);
    *written = required;
    *position = executor->positions.at(representation->mapping);
    if (capacity < required || (required != 0 && !buffer)) {
        return CUSCO_BUFFER_TOO_SMALL;
    }
    if (is_mock(executor)) {
        const auto & state = representation->mapping == executor->active_mapping
            ? executor->mock_state : executor->mock_mappings.at(representation->mapping);
        if (required != 0) memcpy(buffer, state.data(), required);
    } else if (representation->mapping == executor->active_mapping) {
        const size_t copied =
            llama_state_seq_get_data(executor->ctx, buffer, capacity, 0);
        if (copied != required) return CUSCO_BACKEND;
    } else if (required != 0) {
        memcpy(buffer, representation->state.data(), required);
    }
    executor->mapping_export_bytes_copied += required;
    return CUSCO_OK;
} catch (...) {
    return CUSCO_BACKEND;
}

cusco_status cusco_executor_import_mapping(
    cusco_executor * executor, const uint8_t * buffer, size_t size,
    size_t position, cusco_representation ** out) try {
    if (!executor || !out || (size != 0 && !buffer)) return CUSCO_INVALID;
    *out = nullptr;
    if (executor->resident) return CUSCO_INCOMPATIBLE;
    reclaim_unreferenced_representations(executor);
    const uint32_t mapping = executor->next_mapping++;
    uint64_t bytes_copied = size;
    std::vector<uint8_t> imported;
    if (is_mock(executor)) {
        if (size % sizeof(int32_t) != 0) return CUSCO_INCOMPATIBLE;
        std::vector<int32_t> state(size / sizeof(int32_t));
        if (size != 0) memcpy(state.data(), buffer, size);
        executor->mock_mappings.emplace(mapping, std::move(state));
    } else if (size != 0) {
        std::vector<uint8_t> prior;
        if (!snapshot_active_sequence(executor, prior)) {
            return CUSCO_BACKEND;
        }
        bytes_copied += prior.size();
        llama_memory_seq_rm(llama_get_memory(executor->ctx), 0, -1, -1);
        const size_t consumed =
            llama_state_seq_set_data(executor->ctx, buffer, size, 0);
        bytes_copied += size;
        llama_memory_seq_rm(llama_get_memory(executor->ctx), 0, -1, -1);
        const bool rolled_back = prior.empty()
            || llama_state_seq_set_data(
                executor->ctx, prior.data(), prior.size(), 0) == prior.size();
        bytes_copied += prior.size();
        if (!rolled_back) return CUSCO_ROLLBACK_FAILED;
        if (consumed != size) return CUSCO_INCOMPATIBLE;
        imported.resize(size);
        memcpy(imported.data(), buffer, size);
    }
    try {
        executor->block_table.emplace(mapping, 0);
        executor->positions.emplace(mapping, position);
        const uint64_t identity = ++executor->mapping_epoch;
        auto representation = std::unique_ptr<cusco_representation>(
            new cusco_representation{executor, mapping, identity, 1,
                ++executor->completion_fence, std::move(imported)});
        executor->published_mappings.insert(mapping);
        executor->representations.emplace(mapping, representation.get());
        *out = representation.release();
        executor->mapping_import_bytes_copied += bytes_copied;
        return CUSCO_OK;
    } catch (...) {
        executor->published_mappings.erase(mapping);
        executor->representations.erase(mapping);
        executor->positions.erase(mapping);
        executor->block_table.erase(mapping);
        executor->mock_mappings.erase(mapping);
        throw;
    }
} catch (const std::bad_alloc &) {
    return CUSCO_NOMEM;
} catch (...) {
    return CUSCO_BACKEND;
}

uint64_t cusco_executor_active_mapping_identity(const cusco_executor * executor) {
    return executor ? executor->representations.at(executor->active_mapping)->identity : 0;
}
size_t cusco_executor_mapping_count(const cusco_executor * executor) {
    if (!executor) return 0;
    size_t count = 0;
    for (const auto & [mapping, representation] : executor->representations) {
        if (mapping == executor->active_mapping
            || representation->references.load(std::memory_order_acquire) != 0) {
            count++;
        }
    }
    return count;
}
uint64_t cusco_executor_reference_switches(const cusco_executor * executor) {
    return executor ? executor->reference_switches : 0;
}
uint64_t cusco_executor_mapping_fork_bytes_copied(const cusco_executor * executor) {
    return executor ? executor->mapping_fork_bytes_copied : 0;
}
uint64_t cusco_executor_mapping_export_bytes_copied(const cusco_executor * executor) {
    return executor ? executor->mapping_export_bytes_copied : 0;
}
uint64_t cusco_executor_mapping_import_bytes_copied(const cusco_executor * executor) {
    return executor ? executor->mapping_import_bytes_copied : 0;
}
uint64_t cusco_executor_mapping_bytes_copied(const cusco_executor * executor) {
    return executor
        ? executor->mapping_fork_bytes_copied
            + executor->mapping_export_bytes_copied
            + executor->mapping_import_bytes_copied
        : 0;
}
uint32_t cusco_executor_resident_page_stats(
    const cusco_executor * executor, cusco_resident_kv_stats * out) {
    if (!executor || !executor->resident || !out) return 0;
    *out = executor->resident->stats;
    out->active_pages = executor->resident->paths.at(executor->active_mapping).size();
    return 1;
}

uint32_t cusco_executor_resident_kv_stats(cusco_executor * executor, cusco_resident_kv_stats * out) {
    if (!executor || !executor->resident || !out) return 0;
    reclaim_unreferenced_representations(executor);
    return cusco_executor_resident_page_stats(executor, out);
}

uint32_t cusco_executor_graph_recaptures_supported(const cusco_executor *) {
    return 0;
}
uint64_t cusco_executor_graph_recaptures(const cusco_executor *) {
    return 0;
}

cusco_status cusco_executor_replace_state_for_proof(
    cusco_executor * executor,
    const int32_t * tokens,
    size_t count) try {
    if (!executor) {
        return CUSCO_INVALID;
    }
    if (auto * pool = executor->resident.get()) {
        auto & path = pool->paths.at(executor->active_mapping);
        for (const auto segment : path) pool->release(segment.page);
        path.clear();
    } else if (is_mock(executor)) {
        executor->mock_state.clear();
    } else {
        llama_memory_clear(llama_get_memory(executor->ctx), true);
    }
    executor->positions[executor->active_mapping] = 0;
    if (count == 0) {
        return CUSCO_OK;
    }
    cusco_decode_result ignored{};
    return cusco_executor_decode(executor, tokens, count, &ignored);
} catch (const std::bad_alloc &) {
    return CUSCO_NOMEM;
} catch (...) {
    return CUSCO_BACKEND;
}

void cusco_executor_cancel(cusco_executor * executor) {
    if (executor) {
        executor->cancel = true;
    }
}
void cusco_executor_reset_cancel(cusco_executor * executor) {
    if (executor) {
        executor->cancel = false;
    }
}


void cusco_executor_cancel_next_decode_for_proof(cusco_executor * executor) {
    cusco_executor_cancel(executor);
}
