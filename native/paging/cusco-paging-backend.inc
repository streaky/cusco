// Included by ggml-cuda.cu; exported only through the CUDA device registry.
static bool cusco_paging_supported(ggml_backend_dev_t) {
#if defined(FLASH_ATTN_AVAILABLE) && !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    return true;
#else
    return false;
#endif
}
