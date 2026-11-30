#include "ggml-backend.h"
#include "llama.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <exception>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

extern "C" void cusco_experiment_path(const unsigned * pages, unsigned count, unsigned page_size);

namespace {

constexpr int page_size = 8;
constexpr int trunk_size = 2 * page_size;
constexpr int prefill_size = trunk_size + 3;
constexpr int total_size = 3 * page_size;
using Tokens = std::array<llama_token, total_size>;
using Path = std::array<unsigned, 3>;
constexpr Path path_a{6, 2, 8};
constexpr Path path_b{6, 2, 4};

constexpr Tokens tokens(llama_token a, llama_token b, llama_token c) {
    return {101, 247, 319, 457, 593, 673, 761, 827,
            907, 983, 1091, 1151, 1223, 1291, 1361, 1433,
            a, b, c, 347, 419, 523, 631, 709};
}

struct Backend {
    Backend() {
        ggml_backend_load_all();
        llama_backend_init();
    }
    ~Backend() { llama_backend_free(); }
};

// Use the exact same wrapper to explicitly disable mapping for every reference decode.
struct BindPath {
    explicit BindPath(const Path * path) {
        if (path) {
            cusco_experiment_path(path->data(), path->size(), page_size);
        } else {
            cusco_experiment_path(nullptr, 0, 0);
        }
    }
    ~BindPath() { cusco_experiment_path(nullptr, 0, 0); }
};

const float * decode(llama_context * ctx, Tokens & input, llama_seq_id seq,
                     int start, int count, const Path * path, const char * label, int input_offset = -1) {
    std::array<llama_pos, total_size> positions;
    std::array<int32_t, total_size> counts;
    std::array<llama_seq_id *, total_size> sequences;
    std::array<int8_t, total_size> outputs;
    for (int i = 0; i < count; ++i) {
        positions[i] = start + i;
        counts[i] = 1;
        sequences[i] = &seq;
        outputs[i] = 1;
    }
    llama_batch batch{count, input.data() + (input_offset < 0 ? start : input_offset), nullptr, positions.data(),
                     counts.data(), sequences.data(), outputs.data()};
    const BindPath binding(path);
    const int result = llama_decode(ctx, batch);
    if (result != 0) {
        throw std::runtime_error(std::string(label) + " decode at position " +
                                 std::to_string(start) + " returned " + std::to_string(result));
    }
    // Synchronize and retrieve all rows before unbinding or switching paths.
    const float * logits = llama_get_logits(ctx);
    if (!logits) {
        throw std::runtime_error(std::string(label) + " produced no logits");
    }
    return logits;
}

struct Step {
    int start;
    int count;
};

constexpr Step resumed[]{{prefill_size, 2}, {prefill_size + 2, 2}, {total_size - 1, 1}};

std::vector<float> reference(llama_context * ctx, Tokens & input, size_t vocab, const char * label, const Path * holes) {
    const auto mem = llama_get_memory(ctx);
    llama_memory_clear(mem, true);
    // Independent control: no experimental placement or read mask. Fill the
    // stock allocator with an unrelated sequence, then release rows by ordinary
    // sequence-position removal so the stock decoder uses the same geometry.
    if (holes) {
        const int end = int(*std::max_element(holes->begin(), holes->end()) + 1) * page_size;
        for (int start = 0; start < end; start += total_size) {
            decode(ctx, input, 1, start, std::min(total_size, end - start), nullptr, "allocator control", 0);
        }
    }
    std::vector<float> rows;
    rows.reserve(total_size * vocab);
    const auto append = [&](int start, int count) {
        if (holes && start % page_size == 0) {
            const int row = int((*holes)[start / page_size]) * page_size;
            if (!llama_memory_seq_rm(mem, 1, row, row + page_size)) {
                throw std::runtime_error("stock allocator could not release reference page");
            }
        }
        const float * logits = decode(ctx, input, 0, start, count, nullptr, label);
        rows.insert(rows.end(), logits, logits + count * vocab);
    };
    append(0, page_size);
    append(page_size, page_size);
    append(trunk_size, prefill_size - trunk_size);
    for (const auto & step : resumed) {
        append(step.start, step.count);
    }
    return rows;
}

// Physical row order can change GPU reductions. Allow a small absolute error
// near zero and relative error for larger logits, but require exact top-1.
constexpr float abs_tolerance = 0.02f;
constexpr float rel_tolerance = 0.002f;

float tolerance(float magnitude) {
    return abs_tolerance + rel_tolerance * magnitude;
}

struct Comparison {
    size_t rows = 0;
    float max_error = 0.0f;
    float max_fraction = 0.0f;

    void check(const std::vector<float> & expected, const float * actual, size_t vocab,
               int start, int count, const char * branch) {
        for (int i = 0; i < count; ++i) {
            const int pos = start + i;
            const float * ref = expected.data() + pos * vocab;
            const float * got = actual + i * vocab;
            size_t ref_top = 0;
            size_t got_top = 0;
            for (size_t v = 0; v < vocab; ++v) {
                const float error = std::abs(ref[v] - got[v]);
                const float limit = tolerance(std::abs(ref[v]));
                if (!std::isfinite(ref[v]) || !std::isfinite(got[v]) || error > limit) {
                    std::fprintf(stderr, "%s pos %d token %zu: reference %.8g mapped %.8g (limit %.8g)\n",
                                 branch, pos, v, ref[v], got[v], limit);
                    throw std::runtime_error("logits mismatch");
                }
                max_error = std::max(max_error, error);
                max_fraction = std::max(max_fraction, error / limit);
                if (ref[v] > ref[ref_top]) { ref_top = v; }
                if (got[v] > got[got_top]) { got_top = v; }
            }
            if (ref_top != got_top) {
                std::fprintf(stderr, "%s pos %d: reference top-1 %zu, mapped top-1 %zu\n",
                             branch, pos, ref_top, got_top);
                throw std::runtime_error("top-1 mismatch");
            }
            ++rows;
        }
    }
};

void prove(const char * model_path) {
    const Backend backend;
    auto gpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (!gpu) {
        gpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_IGPU);
    }
    if (!gpu || !llama_supports_gpu_offload()) {
        throw std::runtime_error("a llama GPU offload device is required; CPU is not a fallback");
    }
    std::fprintf(stderr, "Using GPU %s\n", ggml_backend_dev_name(gpu));

    ggml_backend_dev_t devices[]{gpu, nullptr};
    auto mp = llama_model_default_params();
    mp.devices = devices;
    mp.split_mode = LLAMA_SPLIT_MODE_NONE;
    mp.n_gpu_layers = -1;
    const std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(model_path, mp), llama_model_free);
    if (!model) {
        throw std::runtime_error("could not load GGUF on the selected GPU");
    }
    if (!llama_model_has_decoder(model.get()) || llama_model_has_encoder(model.get()) ||
        llama_model_is_recurrent(model.get()) || llama_model_is_hybrid(model.get())) {
        throw std::runtime_error("proof requires a decoder-only transformer KV cache");
    }

    auto a = tokens(1511, 1597, 1663);
    auto b = tokens(1721, 1789, 1861);
    const int vocab_count = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
    if (vocab_count <= *std::max_element(a.begin(), a.end()) ||
        vocab_count <= *std::max_element(b.begin(), b.end())) {
        throw std::runtime_error("model vocabulary is too small for the fixed token inputs");
    }
    const size_t vocab = vocab_count;

    auto cp = llama_context_default_params();
    cp.n_ctx = 128;
    cp.n_batch = total_size;
    cp.n_ubatch = total_size;
    cp.n_seq_max = 2;
    cp.kv_unified = true;
    cp.swa_full = true;
    cp.offload_kqv = true;
    cp.type_k = GGML_TYPE_F16;
    cp.type_v = GGML_TYPE_F16;
    const std::unique_ptr<llama_context, decltype(&llama_free)> ctx(llama_init_from_model(model.get(), cp), llama_free);
    if (!ctx || !llama_get_memory(ctx.get())) {
        throw std::runtime_error("could not initialize the GPU KV context");
    }
    const auto mem = llama_get_memory(ctx.get());

    const auto control = [&](Tokens & input, const Path & path, const char * label) {
        const auto contiguous = reference(ctx.get(), input, vocab, label, nullptr);
        auto scattered = reference(ctx.get(), input, vocab, label, &path);
        float max_delta = 0;
        int changed_top = 0;
        for (size_t off = 0; off < scattered.size(); off += vocab) {
            const float * c = contiguous.data() + off;
            const float * s = scattered.data() + off;
            for (size_t i = 0; i < vocab; ++i) {
                max_delta = std::max(max_delta, std::abs(c[i] - s[i]));
            }
            changed_top += (std::max_element(c, c + vocab) - c != std::max_element(s, s + vocab) - s);
        }
        std::printf("%s stock contiguous vs stock scattered: max logit error %.6g, %d/%d top-1 changes\n",
                    label, max_delta, changed_top, total_size);
        return scattered;
    };
    const auto ref_a = control(a, path_a, "reference A");
    const auto ref_b = control(b, path_b, "reference B");
    llama_memory_clear(mem, true);

    Comparison comparison;
    for (int start = 0; start < trunk_size; start += page_size) {
        const float * trunk = decode(ctx.get(), a, 0, start, page_size, &path_a, "mapped trunk");
        comparison.check(ref_a, trunk, vocab, start, page_size, "A trunk");
        comparison.check(ref_b, trunk, vocab, start, page_size, "B trunk");
    }
    // The trunk belongs only to A. B reads it through the physical path, not
    // through sequence membership; its first sequence-owned token is at pos 16.
    if (llama_memory_seq_pos_max(mem, 1) != -1) {
        throw std::runtime_error("sequence 1 was not empty after decoding A's trunk");
    }

    const auto mapped = [&](Tokens & input, llama_seq_id seq, const Path & path,
                            const std::vector<float> & ref, int start, int count, const char * label) {
        const float * logits = decode(ctx.get(), input, seq, start, count, &path, label);
        comparison.check(ref, logits, vocab, start, count, label);
        return logits;
    };
    mapped(a, 0, path_a, ref_a, trunk_size, prefill_size - trunk_size, "mapped A");
    mapped(b, 1, path_b, ref_b, trunk_size, prefill_size - trunk_size, "mapped B");
    if (llama_memory_seq_pos_min(mem, 1) != trunk_size) {
        throw std::runtime_error("sequence 1 unexpectedly owns cells before its branch tail");
    }

    float branch_separation = 0.0f;
    float separation_fraction = 0.0f;
    std::vector<float> a_probe(vocab);
    for (const auto & step : resumed) {
        const float * a_logits = mapped(a, 0, path_a, ref_a, step.start, step.count, "mapped A");
        if (step.start == prefill_size) {
            std::copy_n(a_logits, vocab, a_probe.data());
        }
        const float * b_logits = mapped(b, 1, path_b, ref_b, step.start, step.count, "mapped B");
        if (step.start == prefill_size) {
            // The input token is identical here: only the three earlier tail tokens differ.
            for (size_t v = 0; v < vocab; ++v) {
                const float gap = std::abs(a_probe[v] - b_logits[v]);
                const float noise = tolerance(std::abs(a_probe[v])) + tolerance(std::abs(b_logits[v]));
                branch_separation = std::max(branch_separation, gap);
                separation_fraction = std::max(separation_fraction, gap / noise);
            }
        }
    }
    if (separation_fraction <= 1.0f) {
        throw std::runtime_error("same-token branch logits are not distinct beyond the error budget");
    }
    std::printf("PASS: %zu rows x %zu logits matched with identical top-1 "
                "(max error %.6g, %.1f%% of tolerance); same-token branch gap %.6g\n",
                comparison.rows, vocab, comparison.max_error, comparison.max_fraction * 100.0f,
                branch_separation);
}

} // namespace

int main(int argc, char ** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s MODEL.gguf\n", argv[0]);
        return 2;
    }
    try {
        prove(argv[1]);
        return 0;
    } catch (const std::exception & error) {
        std::fprintf(stderr, "block-path proof failed: %s\n", error.what());
        return 1;
    }
}
