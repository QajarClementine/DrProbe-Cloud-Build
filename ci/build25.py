"""Profile the pinned Step 24 B snapshot using the unmodified Step 23 observer."""
import os, shutil, zipfile, json, subprocess, tempfile
from pathlib import Path
from build23 import observer
import sync24
import portable_cpu as p
from cuda126 import require
HERE=Path(__file__).resolve().parent
OUT=Path.cwd()/'profile25'
R=p.R
B_SNAPSHOT='59d415bbf28b1ecb0a5d4e62c2604f314bcca73c85caa0eb57c277dc57648204'
B_COMMIT='51f8cc55fa8735a101e1321450cb275e4756715a'
def main():
    require(os.environ.get('PROBE_RUNNER')=='github-hosted','hosted runner only')
    p.OUT=p.core.OUT=p.bench.OUT=OUT
    with tempfile.TemporaryDirectory(dir=os.environ['RUNNER_TEMP']) as temp:
        base=Path(temp)
        folder=base/'portable'
        folder.mkdir()
        source,upstream=p.core.checkout(base)
        root=base/'deferred'
        shutil.copytree(source,root)
        # Reconstruct the existing, audited B snapshot in a fresh build folder.
        before={**upstream,**sync24.apply(root)}
        require(p.core.digest(before)==B_SNAPSHOT,'Step 24 B input snapshot changed')
        p.core.verify_inputs(root,before)
        R.update(sync24_commit=B_COMMIT, bench_observer='step23', sync24_expected=B_SNAPSHOT)
        vs=p.cuda126.msvc_environment()
        cuda=p.cuda126.stage(base,R['cuda_packages'])
        mkl=p.check_mkl.stage(base)
        R['mkl_packages']=p.check_mkl.report['packages']
        project=p.bench.retarget(root,cuda,mkl,os.environ['WindowsSDKVersion'].strip('\\/'))
        name=observer(project,base,folder)
        core=p.core.build(vs,cuda,root)
        require(R['msvc_fp_fast'],'upstream options')
        R['core_sha256']=p.core.sha(core)
        built=p.bench.link(project)
        p.bench.inspect(built)
        require(name.lower() in [s.lower() for s in R['direct_dlls']],'CUPTI link')
        p.core.verify_inputs(source,upstream)
        p.core.verify_inputs(root,before)
        require(R['snapshot_after']==B_SNAPSHOT and 'sm_89' in R['architectures'],'snapshot or target')
        require(b'JMS24_SYNC' in built.read_bytes() and b'JMS23_PROFILE' in built.read_bytes(),'both switches required')
        p.inputs(folder)
        p.runtime(base,folder)
        shutil.copyfile(built,folder/p.EXE)
        env=p.limited_env(base)
        p.ctypes.windll.kernel32.SetErrorMode(0x8003)
        txt=p.execute('cpu_smoke',[str(folder/p.EXE),'-c','cpu.txt'],folder,env)
        p.validate('cpu_smoke',txt,folder/'mini_HAADF.bin')
        require(not (folder/'activity23.tsv').exists(),'unexpected profile')
        # No GPU is required for the CPU-only launch and binary dependency check.
        R['gpu_executed']=False
        bundle=base/'observer.zip'
        with zipfile.ZipFile(bundle,'w',zipfile.ZIP_DEFLATED) as pack:
            pack.write(built,'program/JMS25.exe')
            pack.write(folder/name,'program/'+name)
            for f in ('LICENSE','ReadMe.txt'):pack.write(root/f,'notices/'+f)
            for nf in [base/'notices',folder/'notices']:
                for path in nf.rglob('*'):
                    if path.is_file() and path.suffix.lower() in ('.txt','.rtf','.pdf','.html','.md'):
                        key='notices/'+path.relative_to(nf).as_posix()
                        if key not in pack.namelist():pack.write(path,key)
            for f in ('prm_main.display.cpp','JMSBench1.observe.cpp','multislice.observe.cpp','activity23.cpp','records23.h'):
                pack.write(project.parent/f,'source/generated/'+f)
        R['payload']=p.core.sha(bundle)
        ssl=shutil.which('openssl.exe') or str(Path(os.environ['ProgramFiles'])/'Git/usr/bin/openssl.exe')
        subprocess.run([ssl,'cms','-encrypt','-binary','-aes-256-cbc','-in',bundle,'-outform','DER',
                        '-out',OUT/'observer.cms',HERE/'recipient25.pem'],check=True,timeout=120)
        R['status']='passed'
if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    try:main()
    finally:
        (OUT/'report.json').write_text(json.dumps(R,indent=2),encoding='ascii')
        print('Step25 report SHA256',p.core.sha(OUT/'report.json'))
