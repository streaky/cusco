#include "ggml-backend.h"
#include "llama.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <vector>

extern "C" void cusco_experiment_path(const unsigned *, unsigned, unsigned);
extern "C" unsigned long long cusco_reader_calls();
extern "C" void cusco_reader_audit(bool);

namespace {
constexpr int page = 64, chunk = 256, singles = 32, rounds = 3;
constexpr const char * layouts[] = {"packed", "compact-shuffled", "sparse-shuffled"};
using Clock = std::chrono::steady_clock;
using Pages = std::vector<unsigned>;
using Logits = std::array<std::vector<float>, 2>;

struct Backend {
    Backend() { ggml_backend_load_all(); llama_backend_init(); }
    ~Backend() { llama_backend_free(); }
};

struct Binding {
    explicit Binding(const Pages & pages) {
        if (pages.empty()) cusco_experiment_path(nullptr, 0, 0);
        else cusco_experiment_path(pages.data(), unsigned(pages.size()), page);
    }
    ~Binding() { cusco_experiment_path(nullptr, 0, 0); }
};

struct Input {
    llama_seq_id seq = 0;
    std::array<llama_token, chunk> tokens;
    std::array<llama_pos, chunk> pos;
    std::array<int32_t, chunk> counts;
    std::array<llama_seq_id *, chunk> ids;
    std::array<int8_t, chunk> outputs;

    void feed(llama_context * ctx, int start, int length) {
        for (int i = 0; i < length; ++i) {
            const int p = start + i;
            tokens[i] = 512 + (p * 31) % 4096;
            pos[i] = p;
            counts[i] = 1;
            ids[i] = &seq;
            outputs[i] = i == length - 1;
        }
        llama_batch batch{length, tokens.data(), nullptr, pos.data(), counts.data(), ids.data(), outputs.data()};
        if (llama_decode(ctx, batch) != 0) throw std::runtime_error("llama_decode failed");
        llama_synchronize(ctx);
    }
};

void copy_logits(llama_context * ctx, std::vector<float> & out, int vocab) {
    const float * logits = llama_get_logits_ith(ctx, -1);
    if (!logits || !std::all_of(logits, logits + vocab, [](float x) { return std::isfinite(x); })) {
        throw std::runtime_error("missing or non-finite vocabulary logits");
    }
    out.assign(logits, logits + vocab);
}

void check_calls(unsigned long long calls, unsigned long long expected, const char * layout, const char * phase) {
    if (calls != expected) {
        std::fprintf(stderr, "%s %s: reader invoked %llu times; expected %llu\n", layout, phase, calls, expected);
        throw std::runtime_error("wrong attention path or incomplete reader coverage");
    }
}

Logits trial(llama_context * ctx, int trunk, int vocab, int layers, const Pages & pages,
             const char * layout, int round) {
    auto mem = llama_get_memory(ctx);
    llama_memory_clear(mem, true);
    llama_synchronize(ctx);
    const Binding binding(pages);
    Input input;
    Logits result;
    const auto before = cusco_reader_calls();
    const auto prefill_begin = Clock::now();
    for (int pos = 0; pos < trunk; pos += chunk) input.feed(ctx, pos, chunk);
    const auto prefill_end = Clock::now();
    const auto after_prefill = cusco_reader_calls();
    check_calls(after_prefill - before, pages.empty() ? 0 : 1ULL * layers * (trunk / chunk), layout, "prefill");
    copy_logits(ctx, result[0], vocab);

    const auto decode_begin = Clock::now();
    for (int pos = trunk; pos < trunk + singles; ++pos) input.feed(ctx, pos, 1);
    const auto decode_end = Clock::now();
    const auto after_decode = cusco_reader_calls();
    check_calls(after_decode - after_prefill, pages.empty() ? 0 : 1ULL * layers * singles, layout, "decode");
    copy_logits(ctx, result[1], vocab);
    if (llama_memory_seq_pos_max(mem, 0) != trunk + singles - 1) {
        throw std::runtime_error("unexpected final logical KV position");
    }
    if (round >= 0) {
        const double prefill_ms = std::chrono::duration<double, std::milli>(prefill_end - prefill_begin).count();
        const double decode_ms = std::chrono::duration<double, std::milli>(decode_end - decode_begin).count();
        std::printf("timing,%d,%s,%d,%.6f,%.6f,%.6f,%llu,%llu\n", trunk, layout, round, prefill_ms,
                    decode_ms, decode_ms / singles, after_prefill - before, after_decode - after_prefill);
    }
    return result;
}

// Same-reader validation is tight. Stock Flash Attention can round differently;
// report argmax agreement, but do not fail on ties or near-ties by itself.
bool compare(const Logits & ref, const Logits & actual, int trunk, const char * layout, int round, bool stock) {
    bool passed = true;
    constexpr const char * phases[] = {"prefill", "decode"};
    const double max_limit = stock ? 0.5 : 1e-5;
    const double rms_limit = stock ? 0.1 : 1e-6;
    const double cosine_limit = stock ? 0.999 : 1.0 - 1e-10;
    for (size_t phase = 0; phase < ref.size(); ++phase) {
        const auto & a = ref[phase];
        const auto & b = actual[phase];
        double max_abs = 0, squared = 0, dot = 0, norm_a = 0, norm_b = 0;
        for (size_t i = 0; i < a.size(); ++i) {
            const double x = a[i], y = b[i], d = x - y;
            max_abs = std::max(max_abs, std::abs(d));
            squared += d * d;
            dot += x * y;
            norm_a += x * x;
            norm_b += y * y;
        }
        const double rms = std::sqrt(squared / a.size());
        const double cosine = norm_a > 0 && norm_b > 0 ? dot / std::sqrt(norm_a * norm_b) : 0;
        const bool pass = max_abs <= max_limit && rms <= rms_limit && cosine >= cosine_limit;
        std::printf("logits,%d,%s,%d,%s,%s,%.9g,%.9g,%.12g,%td,%td,%.9g,%.9g,%.12g,%d\n",
                    trunk, layout, round, phases[phase], stock ? "stock" : "packed", max_abs, rms, cosine,
                    std::max_element(a.begin(), a.end()) - a.begin(), std::max_element(b.begin(), b.end()) - b.begin(),
                    max_limit, rms_limit, cosine_limit, int(pass));
        passed &= pass;
    }
    return passed;
}

std::array<Pages, 3> make_paths(unsigned count, unsigned capacity) {
    std::array<Pages, 3> paths{Pages(count), Pages(count), Pages(capacity)};
    std::iota(paths[0].begin(), paths[0].end(), 0U);
    paths[1] = paths[0];
    std::iota(paths[2].begin(), paths[2].end(), 0U);
    std::mt19937 rng(0xc05c0 + count);
    std::shuffle(paths[1].begin(), paths[1].end(), rng);
    std::shuffle(paths[2].begin(), paths[2].end(), rng);
    // Include the last physical page so the sparse layout spans its entire arena.
    auto last = std::find(paths[2].begin(), paths[2].end(), capacity - 1);
    if (last >= paths[2].begin() + count) {
        std::iter_swap(last, paths[2].begin() + std::uniform_int_distribution<unsigned>(0, count - 1)(rng));
    }
    paths[2].resize(count);
    return paths;
}

void measure(const char * file) {
    const Backend backend;
    const auto cuda = ggml_backend_reg_by_name("CUDA");
    if (!cuda || ggml_backend_reg_dev_count(cuda) == 0 || !llama_supports_gpu_offload()) {
        throw std::runtime_error("CUDA device required");
    }
    ggml_backend_dev_t devices[]{ggml_backend_reg_dev_get(cuda, 0), nullptr};
    auto mp = llama_model_default_params();
    mp.devices = devices;
    mp.n_gpu_layers = -1;
    mp.split_mode = LLAMA_SPLIT_MODE_NONE;
    const std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(file, mp), llama_model_free);
    char arch[64]{};
    if (!model || llama_model_meta_val_str(model.get(), "general.architecture", arch, sizeof arch) < 0 ||
        std::strncmp(arch, "gemma", 5) != 0 || !llama_model_has_decoder(model.get()) ||
        llama_model_has_encoder(model.get()) || llama_model_is_recurrent(model.get()) || llama_model_is_hybrid(model.get())) {
        throw std::runtime_error("a decoder-only Gemma GGUF is required");
    }
    const int vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
    const int layers = llama_model_n_layer(model.get());
    if (vocab < 4608 || layers <= 0) throw std::runtime_error("unsuitable Gemma model");

    std::puts("kind,trunk_tokens,layout,round,prefill_ms,decode_ms,decode_ms_per_token,prefill_reader_calls,decode_reader_calls");
    std::puts("kind,trunk_tokens,layout,round,phase,reference,max_abs,rms,cosine,reference_top1,actual_top1,max_abs_limit,rms_limit,cosine_limit,pass");
    const Pages unbound;
    bool stock_parity = true;
    for (int trunk : {1024, 4096}) {
        auto cp = llama_context_default_params();
        const unsigned count = (trunk + singles + page - 1) / page;
        cp.n_ctx = count * 4 * page;
        cp.n_batch = cp.n_ubatch = chunk;
        cp.n_seq_max = 1;
        cp.kv_unified = cp.swa_full = cp.offload_kqv = true;
        cp.type_k = cp.type_v = GGML_TYPE_F16;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        const std::unique_ptr<llama_context, decltype(&llama_free)> ctx(llama_init_from_model(model.get(), cp), llama_free);
        if (!ctx || llama_n_ctx(ctx.get()) != cp.n_ctx) throw std::runtime_error("unexpected context capacity");
        const auto paths = make_paths(count, cp.n_ctx / page);
#ifdef CUSCO_STOCK_PAGING
        trial(ctx.get(), chunk, vocab, layers, unbound, "stock", -1);
        trial(ctx.get(), chunk, vocab, layers, paths[0], "packed", -1);
        Logits reference;
        for (int round = 0; round < 4; ++round) {
            for (int slot = 0; slot < 4; ++slot) {
                const int mode = (slot + round) % 4;
                const char * layout = mode ? layouts[mode-1] : "stock";
                auto logits = trial(ctx.get(), trunk, vocab, layers, mode ? paths[mode-1] : unbound, layout, round);
                if (!round && !mode) {
                    reference = std::move(logits);
                } else {
                    for (size_t phase = 0; phase < logits.size(); ++phase) {
                        const auto & a = reference[phase];
                        const auto & b = logits[phase];
                        const bool exact = std::memcmp(a.data(), b.data(), vocab * sizeof(float)) == 0;
                        std::printf("exact,%d,%s,%d,%s,%d\n", trunk, layout, round, phase ? "decode" : "prefill", exact);
                        if (!exact) {
                            compare(reference, logits, trunk, layout, round, true);
                            throw std::runtime_error("paged stock kernel failed bit-for-bit logit parity");
                        }
                    }
                }
            }
        }
#else
        if (trunk == 1024) {
            cusco_reader_audit(true);
            trial(ctx.get(), 768, vocab, layers, paths[2], "operator-audit", -1);
            cusco_reader_audit(false);
        }
        trial(ctx.get(), chunk, vocab, layers, unbound, "stock", -1);
        const auto stock = trial(ctx.get(), trunk, vocab, layers, unbound, "stock", 0);
        trial(ctx.get(), chunk, vocab, layers, paths[0], "packed", -1);

        Logits packed;
        for (int round = 0; round < rounds; ++round) {
            for (int slot = 0; slot < 3; ++slot) {
                const int mode = (slot + round) % 3;
                auto logits = trial(ctx.get(), trunk, vocab, layers, paths[mode], layouts[mode], round);
                const bool first_packed = mode == 0 && round == 0;
                if (!first_packed && !compare(packed, logits, trunk, layouts[mode], round, false)) {
                    throw std::runtime_error("physical placement changed reader logits");
                }
                if (first_packed) stock_parity &= compare(stock, logits, trunk, layouts[mode], round, true);
                if (first_packed) packed.swap(logits);
            }
        }
        // Independently compare stock's unfused attention to stock Flash Attention
        // on exactly the same F16 KV and token inputs; neither uses our reader.
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
        decltype(ctx) unfused(llama_init_from_model(model.get(), cp), llama_free);
        if (!unfused) throw std::runtime_error("could not start independent stock control");
        auto control = trial(unfused.get(), trunk, vocab, layers, unbound, "stock-unfused", 0);
        compare(stock, control, trunk, "stock-unfused-vs-stock-flash", 0, true);
        compare(control, packed, trunk, "reader-vs-stock-unfused", 0, true);
#endif
    }
    if (!stock_parity) throw std::runtime_error("stock Flash Attention parity outside limits; see completed layout trials and stock controls");
}
} // namespace

int main(int argc, char ** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s MODEL.gguf\n", argv[0]);
        return 2;
    }
    llama_log_set([](ggml_log_level level, const char * text, void *) {
        if (level >= GGML_LOG_LEVEL_WARN && level != GGML_LOG_LEVEL_CONT) std::fputs(text, stderr);
    }, nullptr);
    try {
        measure(argv[1]);
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "reader benchmark failed: %s\n", e.what());
        return 1;
    }
}
