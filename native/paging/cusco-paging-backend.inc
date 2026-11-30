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
