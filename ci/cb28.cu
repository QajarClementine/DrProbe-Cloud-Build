// Step 28, 2026-12-25. Complex products in original MulKernel order. GPL-3.0-or-later
#include <cufft.h>
static __device__ __forceinline__ cufftComplex mul28(cufftComplex a, cufftComplex b) {
    cufftComplex z;
    z.x = a.x*b.x - a.y*b.y;
    z.y = a.x*b.y + a.y*b.x;
    return z;
}
#if LOAD28
__device__ cufftComplex jms28load(void *in, unsigned long long i, void *coef, void *) {
    return mul28(static_cast<cufftComplex*>(coef)[i],static_cast<cufftComplex*>(in)[i]);
}
#else
__device__ void jms28store(void *out, unsigned long long i, cufftComplex value, void *coef, void *) {
    static_cast<cufftComplex*>(out)[i] = mul28(static_cast<cufftComplex*>(coef)[i],value);
}
#endif
