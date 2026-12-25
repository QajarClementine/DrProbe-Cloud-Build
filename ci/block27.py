"""Optional launch geometry and short scan for a separate B checkout. GPL-3.0-or-later."""
import sync24
from pathlib import Path
BENCH='test/JMSBench1/multislice.cpp'
BSHA='7643fb200c678e63e0a94bfaf14146b94b5467129ececebaa95fb4d2d137e821'
EXTRA=br"""
// 2026-12-25, separate test. Scope changes to the B24 resident propagation.
namespace {
int requested27() {
    char v[32] = {};
    size_t n = 0;
    if (getenv_s(&n, v, sizeof(v), "JMS27_BLOCK") != 0) return -1;
    if (!n) return 0;
    for (int b : {128, 256, 768}) if (std::to_string(b)==v) return b;
    return -1;
}
bool sparse27() {
    char v[32] = {};
    size_t n = 0;
    return getenv_s(&n, v, sizeof(v), "JMS27_SPARSE") == 0 && std::strcmp(v,"roi12")==0;
}
thread_local unsigned long long count27=0;
thread_local int prior27=0, used27=0;
}
extern "C" int jms27_geom(int base) {
    if (!jms24.active) return base;
    static const int override27=requested27();
    ++count27;
    prior27=base;
    used27=override27>0 ? override27 : base;
    return used27;
}
"""
REAL=br"""
        static const bool roi27=sparse27();
        if (roi27 && !jms24.passes) SeedRngEx(270027);
        if (!var || GetRandomVariantSequence(var)!=0) {
            free(var); return 693;
        }
        if (roi27) {
            static FILE* fp27=nullptr;
            if ((!fp27 && fopen_s(&fp27,"variants27.bin","wb")!=0) ||
                !fp27 || std::fwrite(var,sizeof(int),m_nobjslc,fp27)!=(size_t)m_nobjslc) {
                free(var); return 694;
            }
        }
"""
POINTS=br"""
    // 2026-12-25, opt-in 12 points with the original scan indices and sampling.
    char flag27[32]={};
    size_t len27=0;
    bool select27[40960]={};
    if (getenv_s(&len27,flag27,sizeof(flag27),"JMS27_SPARSE")!=0) return 695;
    const bool limited27=len27>0;
    if (limited27) {
        if (std::strcmp(flag27,"roi12") || pprm->scan.nx!=256 || pprm->scan.ny!=160) return 696;
        std::ifstream fin27("points27.bin",std::ios::binary);
        unsigned pt27=0;
        for(unsigned j27=0;j27<12;++j27){
            if (!fin27.read(reinterpret_cast<char*>(&pt27),4) || pt27>=40960 || select27[pt27]) return 697;
            select27[pt27]=true;
        }
        if(fin27.peek()!=EOF) return 698;
    }
"""
def apply(root):
    changes=sync24.apply(root)
    main,fft,mul=sync24.HASHES
    sig=b'int CJMultiSlice::GPUMultislice(int islc0, int accmode, float weight)'
    data=(root/main).read_bytes().replace(sync24.HELPERS,sync24.HELPERS+b'\n#include <string>\n'+EXTRA)
    data=sync24.inject(data,sig,b'GetRandomVariantSequence(var);',REAL)
    anchor=b'if (jms24.passes % 240u == 0u)'
    data=sync24.inject(data,sig,anchor,br'''if (jms24.passes % (roi27 ? 60u : 240u) == 0u)
                    std::fprintf(stderr,"\nJMS27 base=%d block=%d launches=%llu layers=%d\n",
                                 prior27,used27,count27,m_nobjslc);
                if (jms24.passes % (roi27 ? 60u : 240u) == 0u)''')
    (root/main).write_bytes(data)
    data=(root/fft).read_bytes().replace(sync24.DECL,sync24.DECL+b'extern "C" int jms27_geom(int);\n')
    data=sync24.inject(data,b'int CJFFTCUDAcore::MultiplyC_d(cuComplex * src)',b'm_cuerrLast = ArrayOpMul(m_pcw, src, m_pcw, m_aos1dMult);',br'''// 2026-12-25 local copy only, never change the shared configuration.
    auto geo27 = m_aos1dMult;
    geo27.nBlockSize = jms27_geom(geo27.nBlockSize);
    if (geo27.nBlockSize<=0 || !geo27.uSize) return 7;
    geo27.nGridSize = 1u + (geo27.uSize - 1u) / (unsigned)geo27.nBlockSize;
    m_cuerrLast = ArrayOpMul(m_pcw, src, m_pcw, geo27);''')
    (root/fft).write_bytes(data)
    data=(root/BENCH).read_bytes()
    assert sync24.SHA(data)==BSHA
    data=b'#include <cstdlib>\n#include <cstdio>\n#include <cstring>\n#include <fstream>\n'+data
    sig=b'unsigned int __cdecl singlethread_stem(prm_main *pprm)'
    anchor=b'unsigned int nerr = 0, ierr = 0;'
    data=sync24.inject(data,sig,anchor,POINTS+anchor)
    anchor=b'idx = ix + iy * pprm->scan.nx;'
    data=sync24.inject(data,sig,anchor,anchor+b'\n            if(limited27 && !select27[idx]) continue;')
    (root/BENCH).write_bytes(data)
    return {f:sync24.SHA((root/f).read_bytes()) for f in [*changes,BENCH]}
