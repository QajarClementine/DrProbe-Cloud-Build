"""Separate Step 28 copy, based on opt-in B24. GPL-3.0-or-later."""
import block27,sync24,shutil
from pathlib import Path
HERE=Path(__file__).resolve().parent
def apply(root):
    files=block27.apply(root)
    main='src/JMultiSlice.cpp'
    assert files[main]=='bb925100e8537d5d4cca5169faa9b67cdb8978222472900cb7d0e7266a53ef21'
    d=(root/main).read_bytes().replace(block27.EXTRA,block27.EXTRA+b'\n#include "host28.h"\n')
    sig=b'int CJMultiSlice::GPUMultislice(int islc0, int accmode, float weight)'
    for a,b in [
        (b'if (defer24) {\n            jms24.calls',br'''static const int mode28=read28();
        if(mode28<0 || (mode28 && (!defer24 || bsubframe))) {
            free(var); return fail28("scope",mode28);
        }
        if (defer24) {
            jms24.calls'''),
        (b'nerr = jco->MultiplyC_d(pgr);',b'nerr = (mode28&1) ? 0 : jco->MultiplyC_d(pgr);'),
        (b'nerr = jco->FT();',b'nerr = mode28 ? forward28(jco->GetData_d(),pgr,pro,m_nscx,m_nscy,mode28) : jco->FT();'),
        (b'\n\t\t\tnerr = jco->MultiplyC_d(pro);',b'\n\t\t\tnerr = (mode28&2) ? 0 : jco->MultiplyC_d(pro);'),
        (b'4u * (unsigned)m_nobjslc', b'(4u - !!(mode28&1) - !!(mode28&2)) * (unsigned)m_nobjslc')]:
        d=sync24.inject(d,sig,a,b)
    (root/main).write_bytes(d)
    path=root/block27.BENCH
    d=b'#include <chrono>\nextern "C" int jms28_close();\n'+path.read_bytes()
    sig=b'unsigned int __cdecl singlethread_stem(prm_main *pprm)'
    for a,b in [
        (b'unsigned int nerr = 0, ierr = 0;',br'''// Step 28. Measure from completion of the first point to the last.
    using T28=std::chrono::steady_clock;
    T28::time_point first28, last28;
    unsigned points28=0;
    unsigned int nerr = 0, ierr = 0;'''),
        (b'ierr = run_multislice(&w);',br'''ierr = run_multislice(&w);
            if(++points28==1) first28=T28::now();
            if(points28==(limited27?12u:48u)) last28=T28::now();'''),
        (b'_exit:',br'''_exit:
    if(points28==(limited27?12u:48u))
        std::fprintf(stderr,"\nJMS28_LOOP pixels=%u us=%lld\n",points28-1,
           (long long)std::chrono::duration_cast<std::chrono::microseconds>(last28-first28).count());
    if(jms28_close() && !nerr) nerr=728;''')]:
        d=sync24.inject(d,sig,a,b)
    path.write_bytes(d)
    shutil.copyfile(HERE/'host28.h',root/'src/host28.h')
    return {f:sync24.SHA((root/f).read_bytes()) for f in [*files,'src/host28.h']}
