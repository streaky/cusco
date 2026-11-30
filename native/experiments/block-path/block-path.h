#pragma once

struct ggml_backend_cuda_context;
struct ggml_tensor;

extern "C" void cusco_experiment_path(const unsigned * pages, unsigned count, unsigned page_size);
extern "C" void cusco_reader_bind(const unsigned * pages, unsigned count, unsigned page_size, int start, int tokens);
extern "C" unsigned long long cusco_reader_calls();
extern "C" void cusco_reader_audit(bool enable);

bool cusco_paged_attention(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
