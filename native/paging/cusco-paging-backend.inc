// Included by ggml-cuda.cu; exported only through the CUDA device registry.
static bool cusco_paging_supported(ggml_backend_dev_t dev) {
#if defined(FLASH_ATTN_AVAILABLE) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    const auto * ctx = static_cast<const ggml_backend_cuda_device_context *>(dev->context);
    const int cc = ggml_cuda_info().devices[ctx->device].cc;
    return cc == GGML_CUDA_CC_VOLTA && ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_VOLTA;
#else
    GGML_UNUSED(dev);
    return false;
#endif
}

static void cusco_paging_copy_rows(ggml_backend_dev_t dev, const ggml_tensor * const * tensors,
                                  size_t count, uint32_t from, uint32_t to, uint32_t rows) {
    const auto * ctx = static_cast<const ggml_backend_cuda_device_context *>(dev->context);
    ggml_cuda_set_device(ctx->device);
    for (size_t i = 0; i < count; ++i) {
        const auto * t = tensors[i];
        auto * data = static_cast<char *>(t->data);
        CUDA_CHECK(cudaMemcpyAsync(data + to * t->nb[1], data + from * t->nb[1], rows * t->nb[1],
                                   cudaMemcpyDeviceToDevice, cudaStreamPerThread));
    }
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}
