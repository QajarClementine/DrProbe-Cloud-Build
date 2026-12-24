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

# Keep shape, raster, angles, crystal and deterministic repetitions fixed.
CASES = [(256,16),(512,16),(256,102),(1024,16)]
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


def control(folder,g,z,mode,threads,kind):
    src = dict(seed='make_slices.txt',cel='cpu.txt',sli='replay.txt')[kind]
    lines = (folder/src).read_text(encoding='ascii').splitlines()
    require(len(lines)%2==0,'Invalid template')
    d = dict(zip(lines[::2],lines[1::2]))
    d.update(set_gpu_id='-1' if mode=='cpu' else '0',
             set_cpu_num=str(0 if mode=='gpu' else threads),
             set_sample_thickness_max=str(z), set_num_repeat=str(REPS),
             set_output_file="'test20'")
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
    require(f'{nx} x {ny} x 1 x 32-bit float' in s and 'test20_HAADF.bin' in s,'Missing output')
    thick=re.search(r'maximum sample thickness:\s*([0-9.eE+-]+)',s)
    require(thick and abs(float(thick[1])-(2 if seed else z)*0.19525)<0.0002,'Wrong thickness')
    if kind=='sli':
        require('found 2 slice files' in s and f'({g}, {g})' in s and
                s.count('thickness (nm): 0.19525, variants: 1')==2,'Wrong slice metadata')
    else:
        require('number of atoms: 5' in s and f'{g} x {g} pixels' in s and
                timings['slice_calc_s'] is not None,'CEL generation check failed')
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


def run_case(folder,out,env,report,case,modes,threads,monitor=None,timeout=120,unavailable=None):
    g,z=case
    tag=f'g{g}_z{z}'
    print('\n---',tag,'---',flush=True)
    work=folder/tag
    work.mkdir()
    dst=out/tag
    dst.mkdir()
    c=report['cases'][tag]=dict(grid=[g,g],layers=z,thickness_nm=0.19525*z,
        repeats=REPS,positions=N,propagations=N*REPS,runs={},summary={},errors=[])
    if unavailable is None: unavailable=set()
    imgs={}
    shared={}
    cel=(folder/'mini.cel').read_bytes()
    (work/'mini.cel').write_bytes(cel)
    if not (out/'mini.cel').exists(): (out/'mini.cel').write_bytes(cel)

    def one(mode,phase,kind):
        # Every process gets the same cwd and fixed paths. Remove only this
        # benchmark's previous output in its newly created temporary folder.
        label=mode+'_'+phase
        n=1 if kind=='seed' else threads
        if kind=='sli':
            require(all(sha(work/x)==h for x,h in shared.items()),'Slice changed')
        data=control(folder,g,z,mode,n,kind)
        (work/'job.txt').write_bytes(data)
        (dst/(label+'.txt')).write_bytes(data)
        raw=work/'test20_HAADF.bin'
        raw.unlink(missing_ok=True)
        print(' ',label, end=' ',flush=True)
        row=c['runs'][label]=dict(mode=mode,phase=phase,kind=kind,cpu_threads=0 if mode=='gpu' else n)
        probe=monitor() if monitor and phase=='warm' else None
        if probe: probe.start()
        try:
            t=time.perf_counter()
            with subprocess.Popen([str(folder/EXE),'-c','job.txt'],cwd=work,env=env,
                                  stdin=subprocess.DEVNULL,stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT) as p:
                try:
                    buf=p.communicate(timeout=timeout)[0]
                except subprocess.TimeoutExpired:
                    p.kill()
                    buf=p.communicate()[0]
                    row['timeout']=True
                    unavailable.add(mode)
                except BaseException:
                    p.kill()
                    p.communicate()
                    raise
                row['wall_s']=time.perf_counter()-t
                row['exit_code']=p.returncode
        finally:
            if probe: row['sampling']=probe.stop()
        s=buf.decode('utf8','replace').replace('\r\n','\n').replace('\r','\n')
        s=re.sub(r'(?i)[a-z]:[\\/][^\n]*','<local path>',s)
        (dst/(label+'.log')).write_text(s,encoding='utf-8')
        require(not row.get('timeout'),'Timed out, remaining runs of this mode skipped')
        require(not p.returncode,'JMS exit '+str(p.returncode))
        row.update(parse(s,mode,n,g,z,kind))
        count=4 if kind=='seed' else N
        require(raw.exists() and raw.stat().st_size==4*count,'Output size or path mismatch')
        (dst/(label+'.bin')).write_bytes(raw.read_bytes())
        a=struct.unpack('<%df'%count, raw.read_bytes())
        row['sha256']=sha(raw)
        require(all(math.isfinite(v) and v>0 for v in a) and max(a)>min(a),'Invalid pixels')
        row.update(minimum=min(a),maximum=max(a),total=math.fsum(a))
        if kind!='seed': imgs[label]=a
        print('wall %.3f s, JMS multislice %.3f s'%(row['wall_s'],row['multislice_s']),flush=True)

    try:
        one('cpu','seed','seed')
        shared.update({x:sha(work/x) for x in SLICES})
        c['slice_sha256']=shared
    except (Error,OSError) as e:
        c['errors'].append('seed: '+str(e) if isinstance(e,Error) else 'seed: OS failure')
        checkpoint(report,out)
        print(c['errors'][-1],flush=True)
        return
    # Each mode has one fresh CEL pass and a separate SLI warm-up.
    # Rotate the timed order. Setup, hashes, sampling and validation stay outside wall_s.
    phases=['cel','warm','r1','r2','r3']
    for k,phase in enumerate(phases):
        offset=max(0,k-2)%len(modes)
        for mode in modes[offset:]+modes[:offset]:
            if mode in unavailable: continue
            try:
                one(mode,phase,'cel' if phase=='cel' else 'sli')
            except (Error,OSError) as e:
                msg=mode+'_'+phase+': '+(str(e) if isinstance(e,Error) else 'OS failure '+str(e.errno))
                print(msg,flush=True)
                c['errors'].append(msg)
            finally:
                checkpoint(report,out)
    require(all(sha(work/x)==h for x,h in shared.items()),'Slice changed after measurement')
    base=imgs.get('cpu_r1')
    for key,a in imgs.items():
        if base is not None: c['runs'][key]['vs_cpu_r1']=metrics(base,a)
    for mode in modes:
        names=[mode+'_'+phase for phase in phases]
        rows=[c['runs'].get(name,{}) for name in names]
        if any(n not in imgs for n in names) or base is None: continue
        timed=rows[2:]
        accepted=all(v['vs_cpu_r1']['ok'] for v in rows[1:])
        times=[v['wall_s'] for v in timed]
        ms=[v['multislice_s'] for v in timed]
        summary=dict(sli_ok=accepted,cel_ok=rows[0]['vs_cpu_r1']['ok'],wall_s=band(times),
                     multislice_s=band(ms),program_s=band([v['program_s'] for v in timed]),
                     positions_s=N/median(times),propagations_s=N*REPS/median(times),
                     probes_per_multislice_s=N*REPS/median(ms) if median(ms)>0 else None,
                     cel_once_wall_s=rows[0]['wall_s'],slice_calc_once_s=rows[0]['slice_calc_s'],
                     worst_rel_L2=max(v['vs_cpu_r1']['rel_L2'] for v in timed),
                     worst_peak_scaled=max(v['vs_cpu_r1']['peak_scaled'] for v in timed),
                     sampled_warm=rows[1].get('sampling'))
        c['summary'][mode]=summary
    # Matching individual values are only a diagnostic, never a task counter.
    if all(x+'_r1' in imgs for x in MODES):
        for j in range(1,4):
            key='mix_r'+str(j)
            if all(x+'_r'+str(j) in imgs for x in MODES):
                triples=list(zip(*(imgs[x+'_r'+str(j)] for x in MODES)))
                c['runs'][key]['exact_matches']={
                    'cpu_only':sum(x==m and y!=m for x,y,m in triples),
                    'gpu_only':sum(y==m and x!=m for x,y,m in triples),
                    'both':sum(x==y==m for x,y,m in triples),
                    'neither':sum(x!=m and y!=m for x,y,m in triples)}
    for mode,v in c['summary'].items():
        cpu=c['summary'].get('cpu',{})
        if v['sli_ok'] and cpu.get('sli_ok'):
            v['vs_cpu_wall']=cpu['wall_s']['median']/v['wall_s']['median']
        print('RESULT',tag,mode,'median %.4f s'%v['wall_s']['median'],
              'screen',v['sli_ok'],'CEL',v['cel_ok'],flush=True)
    checkpoint(report,out)


def overview(report,out):
    with (out/'summary.csv').open('w',newline='',encoding='ascii') as fp:
        w=csv.writer(fp)
        w.writerow('case mode cpu_threads sli_ok cel_ok SLI_median_s SLI_min_s SLI_max_s CPU_wall_ratio JMS_multislice_median_s CEL_single_wall_s CEL_single_slice_calc_s positions_per_wall_s probes_per_wall_s max_rel_L2 max_peak_scaled warm_samples warm_peak_board_MiB warm_delta_board_MiB warm_peak_gpu_pct'.split())
        for name,c in report['cases'].items():
            for m,v in c['summary'].items():
                sample=v.get('sampled_warm') or {}
                w.writerow([name,m,c['runs'][m+'_r1']['cpu_threads'],v['sli_ok'],v['cel_ok'],
                    *[v['wall_s'][k] for k in ('median','minimum','maximum')],
                    v.get('vs_cpu_wall'),v['multislice_s']['median'],v['cel_once_wall_s'],
                    v['slice_calc_once_s'],v['positions_s'],v['propagations_s'],
                    v['worst_rel_L2'],v['worst_peak_scaled'],sample.get('samples'),
                    sample.get('peak_used_MiB'),sample.get('delta_MiB'),sample.get('peak_gpu_pct')])
    checkpoint(report,out)
