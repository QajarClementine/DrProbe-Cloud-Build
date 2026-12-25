"""Step 24, 2026-12-25. Apply only to a private copy of upstream 079ff30. GPL-3.0-or-later."""
import hashlib
from pathlib import Path
HASHES={
 'src/JMultiSlice.cpp':'439f84508821e22cec9d621973e66d9e4c0407424bac4aef57e0198dcc5b2855',
 'src/JFFTCUDAcore.cpp':'8bd7652f2375e64252f4279142a2804342afe810956e714d6b429ad999653c1c',
 'src/cu/ArrayOps.cu':'ef1e246c09576a1c95e9011876cd4e2deb386fc89550886922568add82c9a070'}
SHA=lambda x:hashlib.sha256(x).hexdigest()
DECL=b'\n// 2026-12-25 Step 24: opt-in host synchronization policy.\nextern "C" cudaError_t jms24_sync_point();\n'
HELPERS=br"""
// 2026-12-25 Step 24: host synchronization policy for resident, exit-only stacks.
#include <cstdio>
namespace {
struct Jms24State {
    bool active;
    unsigned calls, passes;
    unsigned long long total;
};
thread_local Jms24State jms24 = {};
bool jms24_enabled() {
    char value[32] = {};
    size_t size = 0;
    return getenv_s(&size, value, sizeof(value), "JMS24_SYNC") == 0
        && size > 0 && std::strcmp(value, "probe-v1") == 0;
}
}
extern "C" cudaError_t jms24_sync_point() {
    if (!jms24.active) return cudaDeviceSynchronize();
    ++jms24.calls;
    return cudaSuccess;
}
"""
ENTER=br"""
        // Only the calling host thread may defer these three wrapper sites.
        static const bool requested24 = jms24_enabled();
        const bool defer24 = requested24 && !jms24.active && islc0 == 0
            && m_d_pgr_src == 0 && m_nscx == m_npgx && m_nscy == m_npgy
            && !m_plasmonmc_flg && !m_dif_descan_flg && m_ndet == 1
            && m_ndetslc == 1 && m_det_objslc && m_det_objslc[m_nobjslc] == 0
            && m_imagedet == (int)_JMS_DETECT_INTEGRATED;
        if (defer24) {
            jms24.calls = 0;
            jms24.active = true;
        }
"""
LEAVE=br"""
        // Both normal and early exits drain pending work before readout or cleanup.
        if (defer24) {
            jms24.active = false;
            const cudaError_t rc24 = cudaDeviceSynchronize();
            if (rc24 != cudaSuccess) {
                PostCUDAError("GPUMultislice: deferred synchronization failed", rc24);
                if (!nerr) nerr = 691;
            }
            if (!nerr && jms24.calls != 4u * (unsigned)m_nobjslc) {
                std::fprintf(stderr, "JMS24 error: unexpected synchronization count\n");
                nerr = 692;
            }
            if (!nerr) {
                jms24.total += jms24.calls;
                ++jms24.passes;
                if (jms24.passes % 240u == 0u)
                    std::fprintf(stderr, "\nJMS24_SYNC passes=%u deferred=%llu fences=%u\n",
                                 jms24.passes, jms24.total, jms24.passes);
            }
        }
"""
def inject(data,signature,token,replacement):
    if data.count(signature)!=1:raise ValueError(signature)
    start=data.index(signature)
    end=data.index(b'\n}',start)
    if data[start:end].count(token)!=1:raise ValueError(token)
    return data[:start]+data[start:end].replace(token,replacement)+data[end:]
def apply(root):
    payload={f:(root/f).read_bytes() for f in HASHES}
    if {f:SHA(d) for f,d in payload.items()}!=HASHES:raise ValueError('source drift')
    main,fft,mul=HASHES
    for f,include,signatures in [
      (fft,b'#include "JFFTCUDAcore.h"',[b'int CJFFTCUDAcore::FT(void)',b'int CJFFTCUDAcore::IFT(void)']),
      (mul,b'#include "reduction.cuh"',[b'cudaError_t ArrayOpMul(cuComplex *out_1,'])]:
        d=payload[f].replace(include,include+DECL,1)
        if d.count(DECL)!=1:raise ValueError(f)
        for sig in signatures:d=inject(d,sig,b'cudaDeviceSynchronize();',b'jms24_sync_point();')
        payload[f]=d
    d=payload[main].replace(b'#include <thread>',b'#include <thread>'+HELPERS,1)
    if d.count(HELPERS)!=1:raise ValueError(main)
    sig=b'int CJMultiSlice::GPUMultislice(int islc0, int accmode, float weight)'
    for anchor,extra in [(b'm_status_calc_GPU = _JMS_CALC_STATE_MSA;',ENTER),(b'_CancelMS:',LEAVE)]:
        d=inject(d,sig,anchor,anchor+extra)
    payload[main]=d
    for f,data in payload.items():(root/f).write_bytes(data)
    return {f:SHA(d) for f,d in payload.items()}
