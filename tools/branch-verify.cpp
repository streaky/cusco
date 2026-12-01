#include "cusco_executor.h"
#include "ggml-backend.h"
#include "llama-context.h"
#include "llama.h"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
using Row = std::vector<float>;
constexpr int page = 64, overlap = 17, tail = 64;
constexpr int A = 1, B = 2;
enum class Mode { stock, snapshot, resident, fallback };

bool snapshots(Mode mode) {
    return mode == Mode::snapshot || mode == Mode::fallback;
}
const char * name(Mode mode) {
    switch (mode) {
        case Mode::stock: return "stock-unified-seq-share";
        case Mode::snapshot: return "cusco-snapshot";
        case Mode::resident: return "cusco-resident";
        case Mode::fallback: return "cusco-auto-snapshot";
    }
    std::abort();
}

void require(bool ok, const char * what) {
    if (!ok) throw std::runtime_error(what);
}
void check(cusco_status status, const char * operation) {
    if (status != CUSCO_OK)
        throw std::runtime_error(std::string(operation) + ": status " + std::to_string(status));
}

uint64_t number(const char * text, uint64_t min, uint64_t max) {
    const auto end = text + std::char_traits<char>::length(text);
    uint64_t value = 0;
    const auto result = std::from_chars(text, end, value);
    require(result.ec == std::errc{} && result.ptr == end && value >= min && value <= max,
            "invalid numeric argument");
    return value;
}

struct Options {
    const char * model;
    const char * device;
    int rows;
    uint64_t archive_budget;
    int rounds;

    int prefix_tokens;
    Mode automatic;
    int prefix() const { return prefix_tokens; }
};
struct Output {
    const float * data = nullptr;
    size_t size = 0;
    int32_t greedy = -1;
};

int32_t greedy(const float * data, size_t size) {
    return static_cast<int32_t>(std::max_element(data, data + size) - data);
}

using Representation = std::unique_ptr<cusco_representation, decltype(&cusco_representation_release)>;

class Run {
public:
    Run(const Options & opts, Mode mode) : mode(mode), positions{0} {
        if (mode != Mode::stock) {
            const int rc = mode == Mode::snapshot ? setenv("CUSCO_RESIDENT_KV_BRANCHES", "0", 1)
                                                  : unsetenv("CUSCO_RESIDENT_KV_BRANCHES");
            require(rc == 0, "setting branch selection policy failed");
            cusco_executor * raw = nullptr;
            check(cusco_executor_open_on_device(opts.model, opts.rows, -1, opts.device, &raw), "cusco open");
            executor.reset(raw);
            require(cusco_executor_capabilities(raw).has_mapped_execution, "mapping API unavailable");
            const auto op = cusco_executor_operating_point(raw);
            require((op.gpu_layers == -1 || op.gpu_layers >= op.model_layers)
                    && op.model_layers > 0 && op.device_bytes > 0, "full GPU offload required");
            char arch[64]{};
            size_t len = 0;
            check(cusco_executor_model_architecture(raw, arch, sizeof arch, &len), "model architecture");
            std::printf("allocation mode=%s architecture=%s observed_device_bytes=%llu\n",
                        name(mode), arch, static_cast<unsigned long long>(op.device_bytes));
            cusco_resident_kv_stats stats{};
            require(bool(cusco_executor_resident_kv_stats(raw, &stats)) == (mode == Mode::resident),
                    "wrong native branch mode");
            uint32_t used = 0, total = 0;
            require(cusco_executor_context_slots(raw, &used, &total) && total == unsigned(opts.rows),
                    "Cusco changed the requested context budget");
            cusco_representation * root = nullptr;
            check(cusco_executor_active_representation(raw, &root), "root representation");
            reps.emplace_back(root, cusco_representation_release);
            return;
        }
        ggml_backend_dev_t selected = nullptr;
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            auto dev = ggml_backend_dev_get(i);
            if (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) continue;
            ggml_backend_dev_props props{};
            ggml_backend_dev_get_props(dev, &props);
            const char * id = props.device_id && *props.device_id ? props.device_id : props.name;
            if (id && std::string(id) == opts.device) {
                require(!selected, "ambiguous stock GPU");
                selected = dev;
            }
        }
        require(selected && llama_supports_gpu_offload(), "stock GPU not found");
        size_t free_before = 0, free_after = 0, total = 0;
        ggml_backend_dev_memory(selected, &free_before, &total);
        ggml_backend_dev_t devices[]{selected, nullptr};
        auto mp = llama_model_default_params();
        mp.devices = devices;
        mp.n_gpu_layers = -1;
        mp.split_mode = LLAMA_SPLIT_MODE_NONE;
        mp.check_tensors = true;
        model.reset(llama_model_load_from_file(opts.model, mp));
        require(bool(model), "stock model open failed");
        auto cp = llama_context_default_params();
        cp.n_ctx = cp.n_batch = opts.rows;
        // In unified mode the cache uses the same physical row budget with
        // one stream and supports llama_max_parallel_sequences() logical IDs.
        cp.n_seq_max = 1;
        cp.swa_full = true;
        cp.kv_unified = true;
        if (opts.automatic == Mode::resident) {
            auto resident_params = cp;
            resident_params.offload_kqv = true;
            resident_params.type_k = resident_params.type_v = GGML_TYPE_F16;
            resident_params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
            std::unique_ptr<llama_context, decltype(&llama_free)> resident(
                    llama_init_from_model(model.get(), resident_params), llama_free);
            require(bool(resident), "resident accounting context open failed");
            const auto before = llama_get_memory_breakdown(resident.get());
            require(cusco_paging_init(resident.get(), page) == CUSCO_PAGING_OK,
                    "enabling paging for memory accounting failed");
            const auto * path = resident->cusco_get_paging();
            require(path && path->buffer, "resident page table buffer missing");
            auto * buffer = path->buffer.get();
            const auto type = ggml_backend_buffer_get_type(buffer);
            const auto bytes = ggml_backend_buffer_get_size(buffer);
            const auto baseline = before.find(type);
            const auto baseline_bytes = baseline != before.end() ? baseline->second.context : 0;
            const auto after = llama_get_memory_breakdown(resident.get());
            const auto entry = after.find(type);
            require(bytes > 0 && ggml_backend_buft_get_device(type) == selected &&
                    !ggml_backend_buft_is_host(type) && entry != after.end() &&
                    entry->second.context == baseline_bytes + bytes,
                    "GPU context breakdown must increase by the resident page table buffer size");
            std::printf("resident_page_table context_bytes_added=%zu\n", bytes);
        }
        ctx.reset(llama_init_from_model(model.get(), cp));
        require(bool(ctx) && llama_n_ctx(ctx.get()) == unsigned(opts.rows), "stock context budget mismatch");
        vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
        require(vocab > 4608, "unexpected stock vocabulary");
        ggml_backend_dev_memory(selected, &free_after, &total);
        std::printf("allocation mode=%s observed_device_bytes=%zu\n", name(mode),
                    free_before > free_after ? free_before - free_after : 0);
    }

    cusco_status fork(int source, int dest) {
        require(dest == static_cast<int>(positions.size()), "unexpected branch id");
        if (executor) {
            cusco_prepared_mapping * prepared = nullptr;
            auto status = cusco_executor_prepare_mapping_fork(executor.get(), reps.at(source).get(), &prepared);
            if (status != CUSCO_OK) return status;
            cusco_representation * rep = nullptr;
            status = cusco_executor_commit_mapping(executor.get(), prepared, &rep);
            if (status != CUSCO_OK) return status;
            reps.emplace_back(rep, cusco_representation_release);
        } else {
            if (size_t(dest) >= llama_max_parallel_sequences()) return CUSCO_CONTEXT_LIMIT;
            llama_memory_seq_cp(llama_get_memory(ctx.get()), source, dest, 0, positions.at(source));
            require(llama_memory_seq_pos_max(llama_get_memory(ctx.get()), dest) == positions.at(source) - 1,
                    "stock did not share source sequence");
        }
        positions.push_back(positions.at(source));
        return CUSCO_OK;
    }

    void activate(int id) {
        if (executor) check(cusco_executor_activate_mapping(executor.get(), reps.at(id).get()), "activate mapping");
        active = id;
    }

    cusco_status decode(const int32_t * tokens, int count, Output & out) {
        if (executor) {
            cusco_decode_result result{};
            const auto status = cusco_executor_decode(executor.get(), tokens, count, &result);
            if (status != CUSCO_OK) return status;
            out = {result.logits, result.logits_len, result.token};
        } else {
            // The native executor requests exactly the final output row and
            // returns owned scratch logits plus their greedy token.
            pos.resize(count);
            seq_ids.assign(count, &active);
            n_seq.assign(count, 1);
            want.assign(count, 0);
            want.back() = 1;
            for (int i = 0; i < count; ++i) pos[i] = position() + i;
            const llama_batch batch{count, const_cast<int32_t *>(tokens), nullptr, pos.data(),
                                    n_seq.data(), seq_ids.data(), want.data()};
            const int code = llama_decode(ctx.get(), batch);
            if (code != 0) return code == 1 ? CUSCO_CONTEXT_LIMIT : CUSCO_BACKEND;
            llama_synchronize(ctx.get());
            const float * logits = llama_get_logits_ith(ctx.get(), -1);
            require(logits != nullptr, "stock logits missing");
            stock_logits.assign(logits, logits + vocab);
            out = {stock_logits.data(), stock_logits.size(), greedy(stock_logits.data(), stock_logits.size())};
        }
        require(out.data && out.size > 4608, "executor logits missing");
        positions.at(active) += count;
        submitted += count;
        return CUSCO_OK;
    }

    void release_inactive(int id) {
        require(executor && active != id, "release requires an inactive executor mapping");
        reps.at(id).reset();
    }

    void reset_branches() {
        activate(0);
        if (executor) {
            reps.erase(reps.begin() + 1, reps.end());
        } else {
            for (size_t id = 1; id < positions.size(); ++id)
                require(llama_memory_seq_rm(llama_get_memory(ctx.get()), id, -1, -1), "stock branch removal failed");
        }
        positions.resize(1);
    }

    void clear_stock() {
        require(mode == Mode::stock, "oracle requires stock context");
        llama_memory_clear(llama_get_memory(ctx.get()), false);
        positions.assign(1, 0);
        active = 0;
    }

    int position() const { return positions.at(active); }
    void verify_position(int expected) const {
        require(position() == expected, "wrong submitted position");
        if (executor) {
            uint32_t used = 0, total = 0;
            require(cusco_executor_context_slots(executor.get(), &used, &total)
                    && used == unsigned(expected), "wrong native mapping position");
        } else {
            require(llama_memory_seq_pos_max(llama_get_memory(ctx.get()), active) == expected - 1,
                    "wrong stock sequence position");
        }
    }
    int active_id() const { return active; }
    uint64_t tokens_submitted() const { return submitted; }
    size_t state_size(int id) const {
        return cusco_executor_mapping_state_size(executor.get(), reps.at(id).get());
    }
    uint64_t fork_bytes() const { return executor ? cusco_executor_mapping_fork_bytes_copied(executor.get()) : 0; }
    cusco_resident_kv_stats stats() const {
        cusco_resident_kv_stats stats{};
        require(cusco_executor_resident_kv_stats(executor.get(), &stats) == 1, "resident stats unavailable");
        return stats;
    }

private:
    Mode mode;
    std::unique_ptr<cusco_executor, decltype(&cusco_executor_close)> executor{nullptr, cusco_executor_close};
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model{nullptr, llama_model_free};
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx{nullptr, llama_free};
    std::vector<Representation> reps;
    std::vector<int> positions;
    int active = 0;
    int vocab = 0;
    uint64_t submitted = 0;
    std::vector<llama_pos> pos;
    std::vector<llama_seq_id *> seq_ids;
    std::vector<int32_t> n_seq;
    std::vector<int8_t> want;
    Row stock_logits;
};

std::vector<int32_t> inputs(int id, int count) {
    std::vector<int32_t> tokens;
    tokens.reserve(count);
    for (int i = 0; i < count; ++i) tokens.push_back(512 + ((id * 241 + i * 1717) % 4096));
    return tokens;
}

struct Oracle {
    Row prefix;
    std::vector<Row> continuations;
    Row nested;
};

constexpr int prefill_batch = 256;

void prefill(Run & run, const std::vector<int32_t> & prefix, Output & out) {
    const int size = static_cast<int>(prefix.size());
    for (int start = 0; start < size; start += prefill_batch)
        check(run.decode(prefix.data() + start, std::min(prefill_batch, size - start), out), "prefill");
}

Oracle cold_oracle(Run & stock, const Options & opts, const std::vector<int32_t> & prefix) {
    Oracle oracle;
    oracle.continuations.resize(1 + 2 * opts.rounds);
    for (int id : {A, B}) {
        stock.clear_stock();
        Output out;
        prefill(stock, prefix, out);
        if (id == A) oracle.prefix.assign(out.data, out.data + out.size);
        const auto tokens = inputs(id, opts.rounds + 1);
        for (int i = 0; i < opts.rounds + (id == A); ++i) {
            check(stock.decode(&tokens[i], 1, out), "oracle continuation");
            oracle.continuations[2 * i + (id == B)].assign(out.data, out.data + out.size);
        }
    }
    stock.clear_stock();
    Output out;
    prefill(stock, prefix, out);
    const auto parent = inputs(A, 1);
    const auto child = inputs(B, 2);
    check(stock.decode(parent.data(), 1, out), "nested oracle parent");
    for (const auto token : child) check(stock.decode(&token, 1, out), "nested oracle child");
    oracle.nested.assign(out.data, out.data + out.size);
    stock.clear_stock();
    return oracle;
}

double median(std::vector<double> & samples) {
    std::sort(samples.begin(), samples.end());
    return (samples[(samples.size() - 1) / 2] + samples[samples.size() / 2]) / 2;
}

void trace(Run & run, Mode mode, const Options & opts, const std::vector<int32_t> & prefix, const Oracle & oracle) {
    double max_abs = 0, max_rms = 0;
    bool top1 = true;
    auto compare = [&](Output out, const Row & expected) {
        require(expected.size() == out.size, "logit row width mismatch");
        double squared = 0;
        for (size_t j = 0; j < out.size; ++j) {
            const double diff = double(out.data[j]) - expected[j];
            require(std::isfinite(diff), "non-finite branch/oracle logit");
            squared += diff * diff;
            max_abs = std::max(max_abs, std::abs(diff));
        }
        max_rms = std::max(max_rms, std::sqrt(squared / out.size));
        top1 &= out.greedy == greedy(expected.data(), expected.size());
    };
    const uint64_t submitted_before = run.tokens_submitted();
    Output out;
    prefill(run, prefix, out);
    compare(out, oracle.prefix);
    run.verify_position(opts.prefix());
    check(run.fork(0, A), "fork A");
    check(run.fork(0, B), "fork B");
    cusco_resident_kv_stats forked{};
    if (mode == Mode::resident) {
        forked = run.stats();
        require(forked.page_size == page && forked.capacity_pages == unsigned(opts.rows / page)
                && forked.used_pages == (prefix.size() + page - 1) / page && forked.shared_pages == forked.used_pages
                && forked.mapped_decodes == (prefix.size() + prefill_batch - 1) / prefill_batch,
                "resident fork did not retain the same physical prefix");
    }
    // Prime A, then each measured round performs the same B -> A work in all modes.
    const auto a = inputs(A, opts.rounds + 1);
    const auto b = inputs(B, opts.rounds);
    const auto & continuation = oracle.continuations;
    std::vector<double> a_ms, b_ms;
    for (int i = 0; i < static_cast<int>(continuation.size()); ++i) {
        const int id = (i % 2) ? B : A;
        const auto & tokens = id == A ? a : b;
        uint64_t snapshot_payload = 0;
        if (snapshots(mode)) {
            // Incoming dormant blob is replaced by the outgoing active state.
            // A third, immutable source is dormant after the first switch.
            const uint64_t outgoing = run.state_size(run.active_id());
            const uint64_t incoming = run.state_size(id);
            const uint64_t other = run.state_size(3 - id - run.active_id());
            require(outgoing <= opts.archive_budget && other <= opts.archive_budget - outgoing,
                    "snapshot archive budget cannot hold the trace");
            snapshot_payload = outgoing + incoming;
        }
        const auto start = Clock::now();
        run.activate(id);
        check(run.decode(&tokens[i / 2], 1, out), "decode branch continuation");
        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        run.verify_position(opts.prefix() + 1 + i / 2);
        compare(out, continuation[i]);
        if (i > 0) {
            (id == A ? a_ms : b_ms).push_back(ms);
            std::printf("resume mode=%s branch=%c round=%d switch_plus_first_token_ms=%.3f snapshot_payload_bytes=%llu token=%d\n",
                        name(mode), id == A ? 'A' : 'B', (i - 1) / 2, ms,
                        static_cast<unsigned long long>(snapshot_payload), out.greedy);
        }
    }
    require(run.tokens_submitted() - submitted_before == prefix.size() + continuation.size(), "prefix was resubmitted");
    std::printf("trace mode=%s prefix_tokens=%zu continuation_tokens=%zu replay_tokens=0 vocab=%zu compared_logits=%zu"
                " max_abs=%.8g max_row_rms=%.8g same_top1=%d median_B_ms=%.3f median_A_ms=%.3f fork_copy_bytes=%llu\n",
                name(mode), prefix.size(), continuation.size(), out.size, out.size * (1 + continuation.size()), max_abs, max_rms, top1,
                median(b_ms), median(a_ms), static_cast<unsigned long long>(run.fork_bytes()));
    if (mode == Mode::resident) {
        const auto done = run.stats();
        const uint64_t bytes_per_page = done.bytes_per_page;
        const auto private_pages = [](size_t n) { return (n + page - 1) / page; };
        require(bytes_per_page > 0 && bytes_per_page % page == 0
                && done.shared_pages == forked.used_pages
                && done.used_pages == forked.used_pages + private_pages(a.size()) + private_pages(b.size())
                && done.peak_pages <= done.capacity_pages && done.mapped_decodes == forked.mapped_decodes + continuation.size()
                && run.fork_bytes() == 0, "resident sharing, budget or mapped decode accounting mismatch");
        std::printf("sharing mode=%s shared_pages_at_fork=%u shared_pages_after_writes=%u shared_kv_payload_bytes=%llu"
                    " page_kv_payload_bytes=%llu mapped_decodes=%llu peak_pages=%u\n",
                    name(mode), forked.shared_pages, done.shared_pages,
                    static_cast<unsigned long long>(prefix.size() * (bytes_per_page / page)),
                    static_cast<unsigned long long>(bytes_per_page), static_cast<unsigned long long>(done.mapped_decodes),
                    done.peak_pages);
    } else if (snapshots(mode)) {
        require(run.fork_bytes() > 0, "snapshot fork did not report its serialized copy");
        std::printf("sharing mode=%s shared_pages=0 shared_kv_payload_bytes=0\n", name(mode));
    } else {
        std::printf("sharing mode=%s shared_logical_prefix_rows=%zu physical_pages=unavailable\n", name(mode), prefix.size());
    }
    // Stock's shared-sequence allocator interleaves tails in physical-row
    // order; stock itself need not match contiguous fresh-prefill arithmetic.
    // Keep that discrepancy in the report, not as a tolerance for Cusco.
    require(top1, "branch top token diverged from independent fresh-prefill oracle");
    if (mode != Mode::stock) {
        require(max_abs <= 0.10 && max_rms <= 0.01, "Cusco branch logits diverged from fresh-prefill oracle");
    }
}

void nested_release(Run & run, const Options & opts, const Row & expected) {
    run.reset_branches();
    Output out;
    const auto parent = inputs(A, 1);
    const auto child = inputs(B, 2);
    check(run.fork(0, A), "fork parent");
    run.activate(A);
    check(run.decode(parent.data(), 1, out), "append partial parent");
    check(run.fork(A, B), "fork nested child");
    run.activate(B);
    check(run.decode(child.data(), 1, out), "append nested child");
    run.release_inactive(A);
    // Exercise reclamation and a different mapping before resuming the child.
    run.activate(0);
    check(run.fork(0, 3), "fork sibling");
    run.activate(3);
    const auto sibling = inputs(3, 1);
    check(run.decode(sibling.data(), 1, out), "write sibling");
    run.activate(B);
    check(run.decode(&child[1], 1, out), "resume nested child after parent release");
    run.verify_position(opts.prefix() + 3);
    require(out.size == expected.size() && std::equal(expected.begin(), expected.end(), out.data),
            "nested child logits changed after releasing its parent");
    std::printf("nested_release prefix_tokens=%d compared_logits=%zu exact=1\n", opts.prefix(), out.size);
}

void capacity(Run & run, Mode mode, const Options & opts) {
    run.reset_branches();
    const uint64_t submitted_before = run.tokens_submitted();
    uint64_t offloaded_bytes = 0;
    const char * limit = nullptr;
    int id = 1;
    for (;; ++id) {
        if (mode == Mode::stock && size_t(id) >= llama_max_parallel_sequences()) {
            limit = "stock_sequence_ids";
            break;
        }
        if (snapshots(mode)) {
            // Budget the steady-state archive (including the shared source's
            // snapshot once dormant), not the transient fork/rollback copy.
            const auto outgoing_bytes = run.state_size(run.active_id());
            require(outgoing_bytes > 0, "missing snapshot archive size");
            if (outgoing_bytes > opts.archive_budget - offloaded_bytes) {
                limit = "host_snapshot_archive_bytes";
                break;
            }
            offloaded_bytes += outgoing_bytes;
        }
        check(run.fork(0, id), "capacity fork");
        run.activate(id);
        const auto tokens = inputs(id, tail);
        Output out;
        const auto status = run.decode(tokens.data(), tokens.size(), out);
        if ((mode == Mode::stock && status == CUSCO_CONTEXT_LIMIT)
            || (mode == Mode::resident && status == CUSCO_RESIDENT_POOL_FULL)) {
            limit = mode == Mode::stock ? "stock_kv_placement" : "resident_page_capacity";
            break;
        }
        check(status, "capacity private tail");
        run.verify_position(opts.prefix() + tail);
    }
    require(run.tokens_submitted() - submitted_before == uint64_t(id - 1) * tail, "capacity test submitted extra prefix tokens");
    std::printf("capacity mode=%s ctx_rows=%d prefix_tokens=%d private_tail_tokens=%d warm_branches=%d limit=%s",
                name(mode), opts.rows, opts.prefix(), tail, id - 1, limit);
    if (mode == Mode::resident) {
        const auto stats = run.stats();
        const unsigned trunk_pages = (opts.prefix() + page - 1) / page;
        const unsigned branch_pages = (tail + page - 1) / page;
        const uint64_t occupied_rows = opts.prefix() + uint64_t(id - 1) * tail;
        require(stats.peak_pages <= stats.capacity_pages
                && stats.used_pages == trunk_pages + branch_pages * unsigned(id - 1)
                && stats.capacity_pages - stats.used_pages < branch_pages,
                "resident warm branch count does not match the exhausted physical pool");
        std::printf(" capacity_pages=%u used_pages_at_stop=%u peak_pages=%u private_pages_per_branch=%u",
                    stats.capacity_pages, stats.used_pages, stats.peak_pages, branch_pages);
        std::printf(" unused_rows_in_used_pages=%llu unallocated_rows=%u",
                    static_cast<unsigned long long>(uint64_t(stats.used_pages) * page - occupied_rows),
                    (stats.capacity_pages - stats.used_pages) * page);
    } else if (snapshots(mode)) {
        std::printf(" steady_host_blob_bytes=%llu host_archive_budget_bytes=%llu",
                    static_cast<unsigned long long>(offloaded_bytes), static_cast<unsigned long long>(opts.archive_budget));
    } else {
        std::printf(" stock_sequence_id_limit=%zu", llama_max_parallel_sequences());
    }
    std::puts("");
}

void verify(const Options & opts) {
    const auto prefix = inputs(0, opts.prefix());
    std::printf("budget ctx_rows=%d prefix_tokens=%d page_size=%d tail_tokens=%d rounds=%d snapshot_host_budget_bytes=%llu\n",
                opts.rows, opts.prefix(), page, tail, opts.rounds, static_cast<unsigned long long>(opts.archive_budget));
    Oracle oracle;
    bool passed = true;
    for (auto mode : {Mode::stock, Mode::snapshot, opts.automatic}) {
        Run run(opts, mode);
        if (mode == Mode::stock) oracle = cold_oracle(run, opts, prefix);
        try {
            trace(run, mode, opts, prefix, oracle);
        } catch (const std::runtime_error & error) {
            std::fprintf(stderr, "trace failed: mode=%s: %s\n", name(mode), error.what());
            passed = false;
            continue;
        }
        if (mode == Mode::resident) nested_release(run, opts, oracle.nested);
        capacity(run, mode, opts);
    }
    require(passed, "one or more independent branch traces failed");
    if (opts.automatic == Mode::fallback) {
        require(setenv("CUSCO_RESIDENT_KV_BRANCHES", "1", 1) == 0, "setting forced resident mode failed");
        cusco_executor * raw = nullptr;
        const auto status = cusco_executor_open_on_device(opts.model, opts.rows, -1, opts.device, &raw);
        std::unique_ptr<cusco_executor, decltype(&cusco_executor_close)> executor(raw, cusco_executor_close);
        require(status == CUSCO_INCOMPATIBLE && !executor, "forced resident mode did not reject the fallback case");
        std::puts("forced_resident status=incompatible");
    }
}
} // namespace

int main(int argc, char ** argv) {
    try {
        require(argc >= 4 && argc <= 6, "usage: cusco_branch_verify MODEL CONTEXT SNAPSHOT_BUDGET_BYTES [ROUNDS [PREFIX_TOKENS]]");
        const auto rows = static_cast<int>(number(argv[2], 256, 16384));
        const char * expected = std::getenv("CUSCO_BRANCH_VERIFY_EXPECT");
        const auto automatic = expected && std::string(expected) == "snapshot" ? Mode::fallback : Mode::resident;
        require(!expected || automatic == Mode::fallback || std::string(expected) == "resident",
                "CUSCO_BRANCH_VERIFY_EXPECT must be snapshot or resident");
        Options opts{argv[1], {}, rows,
                     number(argv[3], 1, std::numeric_limits<uint64_t>::max()),
                     argc >= 5 ? static_cast<int>(number(argv[4], 1, 20)) : 5,
                     argc == 6 ? static_cast<int>(number(argv[5], 1, rows)) : std::min(rows / 4, 1024) + overlap,
                     automatic};
        require(opts.rows % 256 == 0, "CONTEXT must be a multiple of 256");
        require(opts.rows >= opts.prefix() + 2 * page + 2 * tail, "CONTEXT too small for the nonaligned branch workload");
        llama_log_set([](ggml_log_level level, const char * text, void *) {
            if (level >= GGML_LOG_LEVEL_WARN && level != GGML_LOG_LEVEL_CONT) std::fputs(text, stderr);
        }, nullptr);
        ggml_backend_load_all();
        llama_backend_init();
        // CUDA_VISIBLE_DEVICES pins the requested UUID. Use the backend's own
        // stable ID rather than assuming nvidia-smi formats PCI domains like CUDA.
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_props props{};
            ggml_backend_dev_get_props(ggml_backend_dev_get(i), &props);
            if (props.type != GGML_BACKEND_DEVICE_TYPE_GPU) continue;
            require(!opts.device && props.device_id, "expected one visible GPU with a stable identity");
            opts.device = props.device_id;
        }
        require(opts.device, "no GPU visible to stock control");
        verify(opts);
        llama_backend_free();
        return 0;
    } catch (const std::exception & ex) {
        std::fprintf(stderr, "branch verification failed: %s\n", ex.what());
        return 1;
    }
}
