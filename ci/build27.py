"""Single selectable build based on B24, no GPU on hosted runner."""
import os,json,shutil,zipfile,subprocess,tempfile
from pathlib import Path
import portable_cpu as p
import block27
from cuda126 import require
HERE=Path(__file__).resolve().parent
OUT=Path.cwd()/'block27'
R=p.R
def main():
    require(os.environ.get('PROBE_RUNNER')=='github-hosted','hosted runner only')
    p.OUT=p.core.OUT=p.bench.OUT=OUT
    with tempfile.TemporaryDirectory(dir=os.environ['RUNNER_TEMP']) as temp:
        base=Path(temp)
        folder=base/'portable'
        folder.mkdir()
        root,before=p.core.checkout(base)
        alt=base/'deferred'
        shutil.copytree(root,alt)
        changes=block27.apply(alt)
        R.update(patch=changes,gpu_executed=False,ci_commit=os.environ['GITHUB_SHA'])
        vs=p.cuda126.msvc_environment()
        cuda=p.cuda126.stage(base,R['cuda_packages'])
        mkl=p.check_mkl.stage(base)
        R['mkl_packages']=p.check_mkl.report['packages']
        p.inputs(folder)
        p.runtime(base,folder)
        env=p.limited_env(base)
        p.ctypes.windll.kernel32.SetErrorMode(0x8003)
        pair={}
        for label,tree in [('C',alt)]:
            print('Building',label)
            project=p.bench.retarget(tree,cuda,mkl,os.environ['WindowsSDKVersion'].strip('\\/'))
            core=p.core.build(vs,cuda,tree)
            p.core.inspect_library(core,tree/p.core.PROJECT)
            require(R['msvc_fp_fast'],'upstream options')
            R['core_sha256']=p.core.sha(core)
            built=p.bench.link(project)
            p.bench.inspect(built)
            p.core.verify_inputs(tree,before if label=='A' else {**before,**changes})
            raw=folder/'mini_HAADF.bin'
            raw.unlink(missing_ok=True)
            shutil.copyfile(built,folder/p.EXE)
            txt=p.execute('cpu_'+label,[str(folder/p.EXE),'-c','cpu.txt'],folder,env)
            p.validate('cpu_'+label,txt,raw)
            pair[label]=built
            for f in ('msbuild.log','bench.log','dependents.txt','imports.txt','link-evidence.txt'):
                (OUT/f).rename(OUT/(label+'_'+f))
            (OUT/(label+'.json')).write_text(json.dumps(R,indent=2),encoding='ascii')
        import struct,math,re
        require(b'JMS27_BLOCK' in built.read_bytes() and b'JMS24_SYNC' in built.read_bytes(),'controls missing')
        inp=(folder/'cpu.txt').read_text()
        p.put(folder/'sparse.txt',inp.replace("8 6","256 160").replace("0.3905 0.292875","3.2 2.0").replace("'mini'","'sparse'"))
        pts=[0,1,255,511,7888,10000,17405,20000,25219,31215,40704,40959]
        data=struct.pack("<12I",*pts)
        (folder/'points27.bin').write_bytes(data)
        t=p.execute('sparse',[str(folder/p.EXE),'-c','sparse.txt'],folder,dict(env,JMS27_SPARSE='roi12'))
        vals=struct.unpack('<40960f',(folder/'sparse_HAADF.bin').read_bytes())
        R['sparse_indices']=pts
        R['sparse_ok']=all(math.isfinite(x) and (x>0 if i in pts else x==0) for i,x in enumerate(vals))
        require(R['tests']['sparse']['exit_code']==0 and t.count('Scanning  x:')==12 and R['sparse_ok'],'CPU sparse')
        (OUT/'sparse12.bin').write_bytes(b''.join(struct.pack('<f',vals[i]) for i in pts))
        p.core.verify_inputs(root,before)
        R.update(files={k:p.core.sha(v) for k,v in pair.items()})
        bundle=base/'pair.zip'
        with zipfile.ZipFile(bundle,'w',zipfile.ZIP_DEFLATED) as pack:
            for label,name in [('C','Blocks27.exe')]:
                pack.write(pair[label],'program/'+name)
            for f in ('LICENSE','ReadMe.txt'):pack.write(root/f,'notices/'+f)
            for nf in [base/'notices',folder/'notices']:
                for path in nf.rglob('*'):
                    if path.is_file() and path.suffix.lower() in ('.txt','.rtf','.pdf','.html','.md'):
                        key='notices/'+path.relative_to(nf).as_posix()
                        if key not in pack.namelist():pack.write(path,key)
            pack.write(project.parent/'prm_main.display.cpp','source/generated/prm_main.display.cpp')
            for f in changes:pack.write(alt/f,'source/C/'+f)
        R['payload']=p.core.sha(bundle)
        ssl=shutil.which('openssl.exe') or str(Path(os.environ['ProgramFiles'])/'Git/usr/bin/openssl.exe')
        subprocess.run([ssl,'cms','-encrypt','-binary','-aes-256-cbc','-in',bundle,'-outform','DER',
                        '-out',OUT/'pair.cms',HERE/'recipient27.pem'],check=True,timeout=120)
        R['status']='passed'
if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    try:main()
    finally:
        (OUT/'report.json').write_text(json.dumps(R,indent=2),encoding='ascii')
        print('Step27 report SHA256',p.core.sha(OUT/'report.json'))
