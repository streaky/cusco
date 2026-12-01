// Included by ggml-cuda.cu after ggml_backend_cuda_device_context.
#if defined(FLASH_ATTN_AVAILABLE) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
bool cusco_paged_supports_shape(int device, uint32_t head_k, uint32_t head_v, uint32_t gqa, float softcap);
bool cusco_paged_supports_op(int device, const ggml_tensor * op);
#endif

static bool cusco_paging_supported(ggml_backend_dev_t dev, uint32_t head_k, uint32_t head_v, uint32_t gqa, float softcap) {
#if defined(FLASH_ATTN_AVAILABLE) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    const auto * ctx = static_cast<const ggml_backend_cuda_device_context *>(dev->context);
    return cusco_paged_supports_shape(ctx->device, head_k, head_v, gqa, softcap);
#else
    GGML_UNUSED_VARS(dev, head_k, head_v, gqa, softcap);
    return false;
#endif
}

static bool cusco_paging_supports_op(int device, const ggml_tensor * op) {
#if defined(FLASH_ATTN_AVAILABLE) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    return cusco_paged_supports_op(device, op);
#else
    GGML_UNUSED_VARS(device, op);
    return false;
#endif
}
