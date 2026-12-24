"""Benchmark pinned JMSBench1. No edits to its code, no execution on import."""
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
from statistics import median
import struct
import subprocess
import time

MODES = ('cpu','gpu','mix')
SLICES = ('STO_test_001.sli','STO_test_002.sli')
REPS, N, LIMIT = 5, 48, 1.e-5
EXE = 'JMSBench1.exe'
COMMIT = '079ff30ac9b3c7414e34c1964b4295ca5ad7836c'


class Error(Exception):
    pass


def require(test, message):
    if not test:
        raise Error(message)


def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1048576), b''):
            h.update(b)
    return h.hexdigest()


# The calibrated Step 20 data set is one ideal [001] SrTiO3 cell.
# Lateral replication changes the periodic box, never z or the raster.
A = 0.3905
LAMBDA_NM = 0.001968748868
BOX = {256:1, 512:1, 1024:2, 1536:3}
LADDER = ((256,16),(256,32),(256,64),(256,102))
TIMED = ((1024,16),(1536,16),(512,102),(1024,102))
CEL_SHA='4cc6ca41f2e9c52f4a080a14880e9a2fc5de8d0d37f93f7365ebd5b4f90eb1f6'


def spec(g):
    k=BOX[g]
    side=k*A
    bound=LAMBDA_NM*g/(3*side)
    require(math.sin(.370)<bound<1,'Detector coverage or asin domain')
    return dict(grid=g,xy_cells=k,atoms=5*k*k,xy_nm=side,z_nm=A,
                dx_pm=1e3*side/g,asin_argument_bound=bound,
                detector_outer_sine=math.sin(.370),passband_mrad=1000*math.asin(bound))


def crystal(folder,g):
    src=folder/'mini.cel'
    require(sha(src)==CEL_SHA,'Unexpected synthetic input')
    k=BOX[g]
    if k==1:return src.read_bytes()
    lines=src.read_text(encoding='ascii').splitlines()
    header=[f'Synthetic ideal cubic SrTiO3 [001] {k}x{k}x1',
            f'0 {k*A:.4f} {k*A:.4f} 0.3905 90 90 90']
    atoms=[]
    for j in range(k):
        for i in range(k):
            for row in lines[2:7]:
                sym,x,y,z,occ,b=row.split()
                atoms.append(f'{sym} {(float(x)+i)/k:.12f} {(float(y)+j)/k:.12f} {z} {occ} {b}')
    require(len(set(atoms))==spec(g)['atoms'],'Duplicate atoms')
    return ('\r\n'.join(header+atoms+['*',''])).encode('ascii')


def control(folder,g,z,mode,threads,kind):
    src = dict(seed='make_slices.txt',cel='cpu.txt',sli='replay.txt')[kind]
    lines = (folder/src).read_text(encoding='ascii').splitlines()
    require(len(lines)%2==0,'Invalid template')
    d = dict(zip(lines[::2],lines[1::2]))
    d.update(set_gpu_id='-1' if mode=='cpu' else '0',
             set_cpu_num=str(0 if mode=='gpu' else threads),
             set_sample_thickness_max=str(z), set_num_repeat=str(REPS),
             set_output_file="'test21'")
    if kind!='sli':
        d['set_slc_grid_samples']=f'{g} {g}'
    if kind=='seed':
        # Slice production only. Do not include this short scan in any timings.
        d.update(set_sample_thickness_max='2',set_num_repeat='1',set_scan_sampling='2 2')
    return ''.join(k+'\r\n'+v+'\r\n' for k,v in d.items()).encode('ascii')


def number(text,mark):
    m=re.search(re.escape(mark)+r'\s*([0-9.eE+-]+)\s+s\b',text)
    return float(m[1]) if m else None


def parse(s, m, threads, g, z, kind):
    gpu=m!='cpu'
    cpu=m!='gpu'
    multi=threads>1 and cpu
    seed=kind=='seed'
    rep=1 if seed else REPS
    nx,ny=(2,2) if seed else (8,6)
    timings={'program_s':number(s,'Total time elapsed:'),
             'multislice_s':number(s,'Multislice calculation finished in'),
             'slice_calc_s':number(s,'Object transmission functions calculated in')}
    for line in s.splitlines():
        if '(GetGPUNum)' in line and not gpu:
            continue
        if re.search(r'\b(error|failed|failure|fallback)\b|CUDA deactivated|turning GPU calculation off',line,re.I):
            raise Error('JMS: '+line.strip()[:180])
    require('JMSBench1 - version' in s and 'Interactive control input' not in s,'Startup failed')
    if gpu:
        require('using CUDA device #0' in s and 'GPU core on device #0.' in s and
                re.search(r'RTX\s+4060\s+Laptop\s+GPU',s,re.I) and
                re.search(r'Compute class\s*:\s*8\.9\b',s),'Unexpected GPU')
    else:
        require('No GPU device.' in s and 'GPU core on device' not in s,'Unexpected GPU enabled')
    if cpu:
        require(re.search(r'-\s*'+str(threads)+r' CPU cores\.',s),'Unexpected CPU count')
    else:
        require(' CPU cores.' not in s,'CPU fallback')
    banner = ('Parallel calculations with GPU and CPU.' if m=='mix' else
              'Calculations with GPU.' if gpu else
              'Parallel calculations with CPU.' if multi else 'Single thread CPU calculations.')
    require(banner in s,'Unexpected processor mode')
    if multi:
        require('Initializing multi-thread STEM' in s and re.search(r'Multislice progress:\s*100\.0%',s),
                'Queue did not finish')
    else:
        points=re.findall(r'Scanning\s+x:\s*(\d+) / \d+\s+y:\s*(\d+) / \d+',s)
        require(points==[(str(x+1),str(y+1)) for y in range(ny) for x in range(nx)],'Raster incomplete')
    require(re.search(r'90\.00\s*-\s*370\.00\s*\|\s*full\s*\|\s*HAADF',s),'Wrong detector')
    require(re.search(r'number of repeats per scan position:\s*'+str(rep)+r'\b',s),'Wrong repetition count')
    require(f'{nx} x {ny} x 1 x 32-bit float' in s and 'test21_HAADF.bin' in s,'Missing output')
    thick=re.search(r'maximum sample thickness:\s*([0-9.eE+-]+)',s)
    require(thick and abs(float(thick[1])-(2 if seed else z)*0.19525)<0.0002,'Wrong thickness')
    if kind=='sli':
        require('found 2 slice files' in s and f'({g}, {g})' in s and
                s.count('thickness (nm): 0.19525, variants: 1')==2,'Wrong slice metadata')
    else:
        require(re.search(r'number of atoms:\s*'+str(spec(g)['atoms'])+r'\b',s) and f'{g} x {g} pixels' in s and
                timings['slice_calc_s'] is not None,'CEL generation check failed')
    side=spec(g)['xy_nm']
    if kind=='sli':
        match=re.search(r'slice \(x, y\) size \(nm\):\s*\(\s*([\d.]+),\s*([\d.]+)',s)
        atoms=[int(v) for v in re.findall(r'loaded slice structure with \d+ atom types and (\d+) atoms',s)]
        require(atoms==[2*BOX[g]**2,3*BOX[g]**2],'Wrong SLI basis')
    else:
        match=re.search(r'cell dimensions .*?\(nm\):\s*([\d.]+)\s+([\d.]+)',s)
    require(match and all(abs(float(v)-side)<1e-5 for v in match.groups()),'Wrong lateral size')
    require(re.search(r'detection #000 at plane #0*'+str(2 if seed else z)+r'\b',s),'Wrong plane')
    if not seed:
        require('active scan range: ((0, 0), (7, 5))' in s and s.count('0.04881')>=2,
                'Wrong raster')
    require(timings['multislice_s'] is not None and timings['program_s'] is not None,'Missing clock')
    return timings


def metrics(a,b):
    delta=[v-u for u,v in zip(a,b)]
    peak=max(map(abs,a))
    worst=max(range(len(delta)),key=lambda i:abs(delta[i]))
    err=abs(delta[worst])
    rel=math.sqrt(math.fsum(v*v for v in delta)/math.fsum(v*v for v in a))
    return dict(rel_L2=rel,max_abs=err,peak_scaled=err/peak,
                relative_total=(math.fsum(b)-math.fsum(a))/math.fsum(a),
                worst_xy=[worst%8,worst//8],ok=(rel<=LIMIT and err/peak<=LIMIT))


def band(a):
    return dict(median=median(a),minimum=min(a),maximum=max(a))


def checkpoint(report,out):
    (out/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='ascii')


class Grid:
    """A separate sandbox and a single immutable CPU slice pair per grid."""
    def __init__(self,folder,out,env,report,g,threads,monitor=None):
        self.g,self.threads,self.monitor=g,threads,monitor
        self.base,self.out,self.env=folder,out,env
        self.work=folder/f'grid{g}'
        self.work.mkdir()
        self.meta=report['grids'][str(g)]=spec(g)
        cel=crystal(folder,g)
        (self.work/'mini.cel').write_bytes(cel)
        (out/f'g{g}.cel').write_bytes(cel)
        self.meta['cel_sha256']=sha(self.work/'mini.cel')
        self.shared=None
        seed=self.meta['seed']={}
        self.call(2,'cpu','seed','seed',out/f'g{g}_seed',seed)
        self.shared=self.meta['slice_sha256']={x:sha(self.work/x) for x in SLICES}

    def verify(self):
        require(sha(self.work/'mini.cel')==self.meta['cel_sha256'],'CEL modified')
        if self.shared:
            require(all(sha(self.work/x)==h for x,h in self.shared.items()),'SLI modified')

    def call(self,z,mode,phase,kind,prefix,row,timeout=480):
        self.verify()
        def path(ext):return Path(str(prefix)+ext)
        threads=1 if kind=='seed' else (0 if mode=='gpu' else self.threads)
        row.update(mode=mode,phase=phase,kind=kind,cpu_threads=threads)
        data=control(self.base,self.g,z,mode,threads,kind)
        (self.work/'job.txt').write_bytes(data)
        path('.txt').write_bytes(data)
        raw=self.work/'test21_HAADF.bin'
        raw.unlink(missing_ok=True)
        print(f'  {self.g} x {z}   {mode}_{phase} ...',flush=True)
        probe=self.monitor() if self.monitor and phase=='warm' else None
        if probe: probe.start()
        try:
            start=time.perf_counter()
            with subprocess.Popen([str(self.base/EXE),'-c','job.txt'],cwd=self.work,env=self.env,
                    stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,stderr=subprocess.STDOUT) as p:
                try:buf=p.communicate(timeout=timeout)[0]
                except subprocess.TimeoutExpired:
                    p.kill()
                    buf=p.communicate()[0]
                    row['timeout']=True
                except BaseException:
                    p.kill()
                    p.communicate()
                    raise
                row.update(wall_s=time.perf_counter()-start,exit_code=p.returncode)
        finally:
            if probe:row['sampling']=probe.stop()
        s=buf.decode('utf8','replace').replace('\r\n','\n').replace('\r','\n')
        s=re.sub(r'(?i)[a-z]:[\\/][^\n]*','<local path>',s)
        path('.log').write_text(s,encoding='utf8')
        if raw.exists() and raw.stat().st_size<=4096:
            path('.bin').write_bytes(raw.read_bytes())
            row['sha256']=sha(raw)
        require(not row.get('timeout'),'Timed out')
        require(not row['exit_code'],'JMS exit '+str(row['exit_code']))
        row.update(parse(s,mode,threads,self.g,z,kind))
        count=4 if kind=='seed' else N
        require(raw.is_file() and raw.stat().st_size==4*count,'Wrong output length')
        vals=struct.unpack(f'<{count}f',raw.read_bytes())
        row['nonfinite']=sum(not math.isfinite(x) for x in vals)
        require(row['nonfinite']==0 and min(vals)>0 and max(vals)>min(vals),'Invalid pixels')
        row.update(minimum=min(vals),maximum=max(vals),total=math.fsum(vals))
        self.verify()
        print('    wall %.4f s   JMS %.4f s'%(row['wall_s'],row['multislice_s']),flush=True)
        return vals


def new_case(report,out,g,z,purpose):
    tag=f'g{g}_z{z}'
    c=report['cases'][tag]=dict(grid=[g,g],layers=z,thickness_nm=A*z/2,
        repeats=REPS,positions=N,propagations=REPS*N,purpose=purpose,runs={},summary={},errors=[])
    dst=out/tag
    dst.mkdir()
    return c,dst


def pilot(folder,out,env,r):
    grids={}
    for g,z in ((1024,16),(1536,16),*LADDER,(512,102),(1024,102)):
        if g not in grids:grids[g]=Grid(folder,out,env,r,g,2)
        c,dst=new_case(r,out,g,z,'single CPU validation')
        row=c['runs']['cpu_r1']={}
        grids[g].call(z,'cpu','r1','sli',dst/'cpu_r1',row,timeout=720)
        checkpoint(r,out)
