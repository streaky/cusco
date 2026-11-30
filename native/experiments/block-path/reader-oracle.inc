// Untimed diagnostic for one query/head of real GPU tensors in each reader mode.
// Deliberately reconstruct the logical K/V sequence on the host; the timed kernel never does this.
thread_local bool audit_reader = false;
thread_local unsigned audited = 0;

static void audit_attention(const ggml_tensor * q, const ggml_tensor * k, const ggml_tensor * v,
                            const ggml_tensor * out, cudaStream_t stream) {
    const int d = k->ne[0];
    const int query = reader.tokens - 1, end = reader.start + reader.tokens;
    if (end < 768) return; // Exercise the sliding lower bound as well as the causal upper bound.
    const unsigned bit = 1u << ((d == 512 ? 2 : 0) + (reader.tokens == 1));
    if (audited & bit) return;
    const int head = q->ne[2] - 1, kv_head = k->ne[2] - 1;
    const int first = d == 256 ? std::max(0, end-512) : 0, n = end-first;
    std::vector<float> query_vec(d), gpu(d);
    std::vector<half> keys(size_t(n)*d), values(keys.size());
    const auto copy_vec = [&](const ggml_tensor * t, size_t offset, float * target) {
        CUDA_CHECK(cudaMemcpyAsync(target, static_cast<const char *>(t->data)+offset, d*sizeof(float), cudaMemcpyDeviceToHost, stream));
    };
    copy_vec(q, query*q->nb[1]+head*q->nb[2], query_vec.data());
    copy_vec(out, head*out->nb[1]+query*out->nb[2], gpu.data());
    for (int p=first; p<end;) {
        const unsigned offset = p % reader.page_size;
        const unsigned row = reader.host_pages.at(p / reader.page_size)*reader.page_size + offset;
        const unsigned len = std::min(unsigned(end-p), reader.page_size-offset);
        const auto copy_rows = [&](const ggml_tensor * t, half * target) {
            const auto * src = static_cast<const char *>(t->data)+row*t->nb[1]+kv_head*t->nb[2];
            CUDA_CHECK(cudaMemcpy2DAsync(target+size_t(p-first)*d, d*sizeof(half), src, t->nb[1],
                                        d*sizeof(half), len, cudaMemcpyDeviceToHost, stream));
        };
        copy_rows(k,keys.data()); copy_rows(v,values.data()); p+=len;
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
    std::vector<double> weights(n), expected(d,0.0);
    for (int i=0; i<n; ++i) {
        double score=0;
        for (int j=0; j<d; ++j) score+=double(query_vec[j])*__half2float(keys[size_t(i)*d+j]);
        weights[i]=score;
    }
    const double peak=*std::max_element(weights.begin(),weights.end());
    double sum=0, worst=0;
    for (int i=0; i<n; ++i) {
        const double w=std::exp(weights[i]-peak); sum+=w;
        for (int j=0; j<d; ++j) expected[j]+=w*__half2float(values[size_t(i)*d+j]);
    }
    for (int j=0; j<d; ++j) {
        const double err=std::abs(expected[j]/sum-gpu[j]);
        GGML_ASSERT(std::isfinite(err)); worst=std::max(worst,err);
    }
    std::printf("operator_audit,head_width=%d,queries=%d,live_rows=%d,max_abs=%.9g\n",d,reader.tokens,n,worst);
    GGML_ASSERT(worst < 0.0001);
    audited |= bit;
}
