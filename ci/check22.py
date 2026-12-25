"""Two fresh, isolated Windows builds. No edits to upstream .cpp or .cu files."""
from pathlib import Path
import json,os,sys,subprocess,shutil,tempfile,zipfile,csv,math
import portable_cpu as p
import bench21 as b

OUT=Path.cwd()/'diagnostics22'
HERE=Path(__file__).resolve().parent
R=dict(ci_commit=os.environ['GITHUB_SHA'],upstream=b.COMMIT,run_id=os.environ['GITHUB_RUN_ID'],
       grids={},builds={},cases={},status='incomplete')
def attach(project):
    src=project.parent/'multislice.cpp'
    s=src.read_bytes()
    b.require(b.sha(src)=='7643fb200c678e63e0a94bfaf14146b94b5467129ececebaa95fb4d2d137e821','bench source')
    marker=b'// prepare result containers of the prm_main object linked by the function interface'
    b.require(marker in s and b'CJMultiSlice jms;' in s,'single-thread entry')
    s=s.replace(b'#include "string_format.h"',b'#include "string_format.h"\n#include "jms22.hpp"',1)
    s=s.replace(b'CJMultiSlice jms;',b'j22::Probe jms;\n    if(j22::active())pprm->cpu_num=1;',1)
    s=s.replace(marker,b'if(j22::active()) return jms.diagnose(pprm->gpu_id>=0,scan_step_x,scan_step_y);\n    '+marker,1)
    (project.parent/'multislice.trace.cpp').write_bytes(s)
    shutil.copyfile(HERE/'jms22.hpp',project.parent/'jms22.hpp')
    source=project.read_text().replace('Include="multislice.cpp"', 'Include="multislice.trace.cpp"')
    project.write_text(source)
    files=p.R['bench_sources']
    files[files.index('multislice.cpp')]='multislice.trace.cpp'
    p.R.update(generated_project=b.sha(project),trace=b.sha(project.parent/'multislice.trace.cpp'))

def trial(folder,work,env,g,kind,exe):
    tag=f'{kind}_{g}'
    ctrl=b.control(folder,g,102,'cpu',1,'sli')
    (work/'job.txt').write_bytes(ctrl)
    t=work/'trace22.csv'
    t.unlink(missing_ok=True)
    env=dict(env,JMS22_TRACE='controlled-v1')
    c=subprocess.run([str(exe),'-c','job.txt'],cwd=work,env=env,stdin=subprocess.DEVNULL,
                     stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=420)
    (OUT/(tag+'.log')).write_bytes(c.stdout)
    print(tag,c.returncode,c.stdout.decode('utf8','replace')[-320:])
    if t.exists():shutil.copy2(t,OUT/(tag+'.csv'))
    b.require(not c.returncode and f'JMS22 TRACE COMPLETE {g} CPU'.encode() in c.stdout,'trace failure')
    a=list(csv.DictReader(t.open()))
    b.require(all(math.isfinite(float(v)) for r in a for k,v in r.items() if k!='mode'),'nonfinite')
    rows={r['mode']:r for r in a if r['ix']=='0' and r['z']=='102'}
    result=R['cases'][tag]=dict(coeff_sha=b.sha(work/'coeff22.bin'),trace_sha=b.sha(t),
                               sliced=[b.sha(work/f) for f in b.SLICES])
    result['summary']={k:float(v['ring64']) for k,v in rows.items()}
    print(tag,result)
    b.require(float(rows['CCCC']['wave_rel'])==0 and rows['nativeC']['ring64']==rows['CCCC']['ring64'],'CPU replay mismatch')

def main():
    b.require(os.environ.get('PROBE_RUNNER')=='github-hosted','Use hosted Windows')
    p.OUT=p.core.OUT=p.bench.OUT=OUT
    with tempfile.TemporaryDirectory(dir=os.environ['RUNNER_TEMP']) as tmp:
        base=Path(tmp)
        folder=base/'portable'
        folder.mkdir()
        root,before=p.core.checkout(base)
        alt=base/'precise22'
        shutil.copytree(root,alt)
        target=alt/p.core.PROJECT
        raw=target.read_bytes()
        b.require(raw.count(b'<FloatingPointModel>Fast<')==1,'Expected Release flag')
        target.write_bytes(raw.replace(b'<FloatingPointModel>Fast<',b'<FloatingPointModel>Precise<'))
        p.inputs(folder)
        p.runtime(base,folder)
        vs=p.cuda126.msvc_environment()
        cuda=p.cuda126.stage(base,p.R['cuda_packages'])
        mkl=p.check_mkl.stage(base)
        p.R['mkl_packages']=p.check_mkl.report['packages']
        env=p.limited_env(base)
        p.ctypes.windll.kernel32.SetErrorMode(0x8003)
        grids={}
        bundle=base/'payload.zip'
        with zipfile.ZipFile(bundle,'w',zipfile.ZIP_DEFLATED) as pack:
            for name in ('LICENSE','ReadMe.txt'):
                pack.write(root/name,'notices/'+name)
            for path in (base/'notices').rglob('*'):
                if path.is_file() and path.suffix.lower() in ('.txt','.rtf','.pdf','.html','.md'):
                    pack.write(path,'notices/Intel/'+path.relative_to(base/'notices').as_posix())
            for label,tree in [('original',root),('precise',alt)]:
                project=p.bench.retarget(tree,cuda,mkl,os.environ['WindowsSDKVersion'].strip('\\/'))
                attach(project)
                lib=p.core.build(vs,cuda,tree)
                b.require(p.R['msvc_fp_fast']==(label=='original'),'unexpected compiler flag')
                p.R['core_sha256']=b.sha(lib)
                built=p.bench.link(project)
                p.bench.inspect(built)
                exe=folder/(b.EXE if label=='original' else 'Precise22.exe')
                shutil.copy2(built,exe)
                for fn in ('bench.log','msbuild.log','dependents.txt','link-evidence.txt'):
                    shutil.copy2(OUT/fn,OUT/(label+'_'+fn))
                inputs=dict(before)
                if label=='precise':
                    inputs[p.core.PROJECT]=b.sha(target)
                p.core.verify_inputs(tree,inputs)
                R['builds'][label]=dict(binary_sha=b.sha(exe),core_sha=b.sha(lib),fast=p.R['msvc_fp_fast'])
                (OUT/(label+'.json')).write_text(json.dumps(p.R,indent=2),encoding='ascii')
                pack.write(exe,label+'22.exe')
                if label=='original':
                    for name in ('prm_main.display.cpp','multislice.trace.cpp'):
                        pack.write(project.parent/name,'source/'+name)
                for g in (256,512,1024):
                    if label=='original':grids[g]=b.Grid(folder,OUT,env,R,g,1)
                    grids[g].verify()
                    trial(folder,grids[g].work,env,g,label,exe)
                    grids[g].verify()
                    b.checkpoint(R,OUT)
        p.core.verify_inputs(root,before)
        R['payload']=b.sha(bundle)
        ssl=shutil.which('openssl.exe') or str(Path(os.environ['ProgramFiles'])/'Git/usr/bin/openssl.exe')
        subprocess.run([ssl,'cms','-encrypt','-binary','-aes-256-cbc','-in',bundle,'-outform','DER',
                        '-out',OUT/'payload.cms',HERE/'recipient22.pem'],check=True,timeout=120)
        R['status']='passed'
if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    try:main()
    finally:
        b.checkpoint(R,OUT)
        print('Step22 report SHA256',b.sha(OUT/'report.json'))
