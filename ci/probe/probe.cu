// Compile and link only. This program requires a CUDA device and cuFFT at runtime.
#include <cuda_runtime.h>
#include <cooperative_groups.h>
#include <cufft.h>
#include <type_traits>

#if !defined(_MSVC_LANG) || _MSVC_LANG < 201703L
#error The host preprocessor must use C++17 or newer.
#endif
static_assert(std::is_trivially_copyable_v<cufftComplex>, "Expected plain complex elements");

#if !defined(_MSC_VER) || !defined(_M_X64)
#error This check requires MSVC x64.
#endif
#if CUDART_VERSION != 12060 || CUFFT_VER_MAJOR != 11 || CUFFT_VER_MINOR != 3
#error Unexpected CUDA runtime or cuFFT headers.
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ != 890
#error Unexpected GPU architecture.
#endif

extern "C" __global__ void fill_probe(cufftComplex *data) {
    const unsigned int i = cooperative_groups::this_thread_block().thread_rank();
    data[i].x = (i == 0) ? 1.0f : 0.0f;
    data[i].y = 0.0f;
}

int main() {
    cufftComplex *data = nullptr;
    if (cudaMalloc(&data, 64 * sizeof(*data)) != cudaSuccess) return 1;
    fill_probe<<<1, 64>>>(data);
    cufftHandle plan;
    int rc = 2;
    if (cufftPlan2d(&plan, 8, 8, CUFFT_C2C) == CUFFT_SUCCESS) {
        if (cufftExecC2C(plan, data, data, CUFFT_FORWARD) == CUFFT_SUCCESS &&
            cudaDeviceSynchronize() == cudaSuccess) rc = 0;
        cufftDestroy(plan);
    }
    cudaFree(data);
    return rc;
}
