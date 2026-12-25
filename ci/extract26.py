"""Step 26. Copy three unchanged definitions to a standalone bench, never edit the source."""
import hashlib
from pathlib import Path
SHA=lambda b:hashlib.sha256(b).hexdigest()
UP='ef1e246c09576a1c95e9011876cd4e2deb386fc89550886922568add82c9a070'
B='eb24c0d8ce3cecbd17bbd157b2f4f3aca91ff72f52b695d5933891199792ffdd'
SIGS=['__global__ void MulKernel(', '__global__ void MulScaKernel(', 'cudaError_t GetOptimizedMultStats(']
def extract(data):
    if SHA(data) not in (UP,B):raise ValueError('ArrayOps.cu changed')
    bodies=[]
    for s in SIGS:
        start=s.encode()
        if data.count(start)!=1:raise ValueError(s)
        i=data.index(start);j=data.index(b'\n}',i)+2
        bodies.append(data[i:j])
    return data[:data.index(b'#include')]+b'// 2026-12-25: standalone Step 26 excerpt; definitions unmodified.\n\n'+b'\n\n'.join(bodies)+b'\n'
if __name__=='__main__':
    import sys
    payload=extract(Path(sys.argv[1]).read_bytes())
    Path('kernels26.cuh').write_bytes(payload)
    print(SHA(payload))
