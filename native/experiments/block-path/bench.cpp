#include "block-path.h"
#include "ggml-backend.h"
#include "llama.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr int page = 64, chunk = 256, singles = 32;
using Clock = std::chrono::steady_clock;
using Pages = std::vector<unsigned>;
struct Mode { const char * name; unsigned stride; bool replay; };
constexpr Mode modes[] = {{"stock-share",0,false},{"bound-dense",1,false},{"bound-2x",2,false},
                          {"bound-4x",4,false},{"stock-replay",0,true}};

// A normal prefill returns logits for its last token, not a vocabulary row per input token.
struct Input {
    std::array<llama_token, chunk> tokens;
    std::array<llama_pos, chunk> pos;
    std::array<int32_t, chunk> counts;
    std::array<llama_seq_id *, chunk> ids;
    std::array<int8_t, chunk> outputs;
    unsigned binding_size;
    void feed(llama_context * ctx, llama_seq_id seq, int start, int length, int trunk, const Pages & pages) {
        for (int off = 0; off < length; off += chunk) {
            int n = std::min(chunk, length - off);
            for (int i = 0; i < n; ++i) {
                int p = start + off + i;
                tokens[i] = 512 + (p * 31 + (p < trunk ? 0 : seq * 997)) % 4096;
                pos[i] = p; counts[i] = 1; ids[i] = &seq; outputs[i] = i == n-1;
            }
            llama_batch batch{n,tokens.data(),nullptr,pos.data(),counts.data(),ids.data(),outputs.data()};
            cusco_experiment_path(pages.empty() ? nullptr : pages.data(), pages.size(), binding_size);
            if (llama_decode(ctx,batch) != 0) throw std::runtime_error("decode failed");
        }
    }
};

void trial(llama_context * ctx, int trunk, Mode mode, int rep, unsigned sweep_size = 0, unsigned midpoint_gap = 0) {
    auto mem = llama_get_memory(ctx);
    llama_memory_clear(mem,true);
    Pages a,b;
    if (sweep_size) {
        // Each 256-token extent is kept intact. Subdividing its description
        // must never move a token, including in the two private tails.
        constexpr unsigned extent = 256;
        const auto path = [&](unsigned tail_offset, unsigned tail_length) {
            Pages pages;
            for (unsigned pos = 0; pos < unsigned(trunk) + tail_length; ++pos) {
                const unsigned base = pos < unsigned(trunk)
                    ? pos/extent * extent*mode.stride + pos%extent
                    : unsigned(trunk)*mode.stride + tail_offset + (pos-trunk);
                const unsigned row = base + (pos >= unsigned(trunk)/2 ? midpoint_gap : 0);
                if (pos%sweep_size == 0) pages.push_back(row/sweep_size);
                if (pages[pos/sweep_size]*sweep_size + pos%sweep_size != row)
                    throw std::runtime_error("page size changed physical token placement");
            }
            return pages;
        };
        a = path(0,page);
        b = path(extent,page+singles);
    } else if (mode.stride) {
        for (int i=0; i<trunk/page; ++i) a.push_back(i*mode.stride);
        b = a;
        a.push_back(a.size()*mode.stride);
        b.push_back((b.size()+1)*mode.stride);
        b.push_back((b.size()+1)*mode.stride);
    }
    Input input;
    input.binding_size = sweep_size ? sweep_size : page;
    llama_synchronize(ctx);
    auto mark = Clock::now();
    auto elapsed = [&] {
        llama_synchronize(ctx);
        auto now = Clock::now();
        double ms = std::chrono::duration<double,std::milli>(now-mark).count();
        mark = now;
        return ms;
    };
    input.feed(ctx,0,0,trunk,trunk,a);
    double prefill = elapsed();
    // Give A a private page and keep it live. No state import/export for any mode.
    input.feed(ctx,0,trunk,page,trunk,a);
    elapsed();
    if (mode.replay) input.feed(ctx,1,0,trunk,trunk,b);
    else if (!mode.stride) llama_memory_seq_cp(mem,0,1,0,trunk);
    input.feed(ctx,1,trunk,page,trunk,b);
    double fork = elapsed();
    for (int i=0; i<singles; ++i) input.feed(ctx,1,trunk+page+i,1,trunk,b);
    double decode = elapsed();
    cusco_experiment_path(nullptr,0,0);
    const float * logits = llama_get_logits_ith(ctx,-1);
    if (!logits || !std::isfinite(logits[0]) || llama_memory_seq_pos_max(mem,1) != trunk+page+singles-1)
        throw std::runtime_error("invalid branch output");
    if (rep >= 0) {
        if (sweep_size) std::printf("sweep,%d,%s,%u,%d,%.3f,%.3f,%.3f\n",trunk,mode.name,sweep_size,rep,prefill,fork,decode/singles);
        else std::printf("sample,%d,%s,%d,%.3f,%.3f,%.3f\n",trunk,mode.name,rep,prefill,fork,decode/singles);
        std::fflush(stdout);
    }
}

void measure(const char * file, bool sweep, bool gaps) {
    ggml_backend_load_all();
    llama_backend_init();
    auto gpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (!gpu || !llama_supports_gpu_offload()) throw std::runtime_error("CUDA device required");
    ggml_backend_dev_t devices[]{gpu,nullptr};
    auto mp = llama_model_default_params(); mp.devices=devices; mp.n_gpu_layers=-1; mp.split_mode=LLAMA_SPLIT_MODE_NONE;
    std::unique_ptr<llama_model,decltype(&llama_model_free)> model(llama_model_load_from_file(file,mp),llama_model_free);
    if (!model || llama_vocab_n_tokens(llama_model_get_vocab(model.get())) < 4608) throw std::runtime_error("unsuitable model");
    // Same allocated capacity in every mode; only occupied physical span changes.
    auto cp=llama_context_default_params(); cp.n_ctx=4*(4096+4*page); cp.n_batch=chunk; cp.n_ubatch=chunk;
    cp.n_seq_max=2; cp.kv_unified=true; cp.swa_full=true; cp.offload_kqv=true; cp.type_k=cp.type_v=GGML_TYPE_F16;
    std::unique_ptr<llama_context,decltype(&llama_free)> ctx(llama_init_from_model(model.get(),cp),llama_free);
    if (!ctx) throw std::runtime_error("context allocation failed");
    if (gaps) {
        constexpr unsigned widths[]{0,64,256,1024,4096,12288};
        trial(ctx.get(),512,modes[1],-1,page,64);
        std::puts("kind,trunk_tokens,midpoint_gap_rows,page_size,round,trunk_ms,B_ready_ms,B_decode_ms_per_token");
        for (int rep=0; rep<3; ++rep) for (int i=0; i<6; ++i) {
            const auto gap = widths[(i+2*rep)%6];
            const auto label = std::to_string(gap);
            trial(ctx.get(),4096,{label.c_str(),1,false},rep,page,gap);
        }
        return;
    }
    if (sweep) {
        constexpr unsigned sizes[]{16,64,256};
        for (unsigned size : sizes) trial(ctx.get(),256,modes[1],-1,size);
        std::puts("kind,trunk_tokens,layout,page_size,round,trunk_ms,B_ready_ms,B_decode_ms_per_token");
        for (int rep=0; rep<6; ++rep) for (int i=0; i<6; ++i) {
            int index=(i+rep)%6;
            trial(ctx.get(),4096,modes[index%2 ? 3 : 1],rep,sizes[index/2]);
        }
        return;
    }
    for (auto mode : modes) trial(ctx.get(),page,mode,-1);
    // Rotate ordering between rounds; preserve raw samples, report medians.
    std::puts("kind,trunk_tokens,mode,round,trunk_ms,B_ready_ms,B_decode_ms_per_token");
    for (int rep=0; rep<3; ++rep) for (int trunk : {1024,4096}) for (int i=0; i<5; ++i)
        trial(ctx.get(),trunk,modes[(i+rep*2)%5],rep);
}
}
int main(int argc,char **argv) {
    const bool sweep = argc == 3 && std::strcmp(argv[2],"--page-sweep") == 0;
    const bool gaps = argc == 3 && std::strcmp(argv[2],"--gap-sweep") == 0;
    if (argc != 2 && !sweep && !gaps) {
        std::fprintf(stderr, "usage: %s MODEL.gguf [--page-sweep | --gap-sweep]\n", argv[0]);
        return 2;
    }
    // Keep proof validation enabled; suppress per-batch diagnostic I/O for timing.
    llama_log_set([](ggml_log_level level,const char * text,void *) { if (level >= GGML_LOG_LEVEL_WARN && level != GGML_LOG_LEVEL_CONT) std::fputs(text,stderr); },nullptr);
    try { measure(argv[1],sweep,gaps); llama_backend_free(); return 0; }
    catch (const std::exception & e) { std::fprintf(stderr,"benchmark failed: %s\n",e.what()); return 1; }
}
