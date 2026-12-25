"""Single selectable build based on B24, no GPU on hosted runner."""
import os,json,shutil,zipfile,subprocess,tempfile
from pathlib import Path
import portable_cpu as p
import fusion28
from cuda126 import require
HERE=Path(__file__).resolve().parent
OUT=Path.cwd()/'fusion28'
R=p.R
def compile28(cuda,tree,base,changes):
    R['ir']={}
    with (tree/'src/ir28.h').open('w',encoding='ascii') as h:
        for tag,val in [('ld',1),('st',0)]:
            f=base/('cb28'+tag+'.fatbin')
            cmd=[str(cuda/'bin/nvcc.exe'),'-gencode=arch=compute_89,code=lto_89','-dc','-fatbin', '-DLOAD28='+str(val),str(HERE/'cb28.cu'),'-o',str(f)]
            print(' '.join(cmd),flush=True)
            subprocess.run(cmd,check=True,timeout=120)
            data=f.read_bytes()
            require(len(data)>512,'fatbin')
            R['ir'][tag]=dict(bytes=len(data),sha256=p.core.sha(f),args=cmd[1:5])
            print('alignas(16) static const unsigned char ir28'+tag+'[]={',file=h)
            for j in range(0,len(data),32):print(','.join(map(str,data[j:j+32]))+',',file=h)
            print('};',file=h)
    changes['src/ir28.h']=p.core.sha(tree/'src/ir28.h')
def runtime28(base,folder):
    import sys
    R['jit_packages']={};R['jit_dlls']={}
    for name,size,digest,api in [
        ('cuda_nvrtc',188661594,'b1221a95a3758561bc73c56905743730f7459cbaff54a4870aa899fa3489219e','nvrtcVersion'),
        ('libnvjitlink',153235665,'035445b0be5f7cf4b7ee26f0a476de9d25322857b728df270bb11f3e61d0623f','nvJitLinkVersion')]:
        meta=dict(url=p.REDIST+f"{name}/windows-x86_64/{name}-windows-x86_64-12.6.85-archive.zip",bytes=size,sha256=digest)
        archive=p.cuda126.download(name,meta,base)
        R['jit_packages'][name]=meta
        with zipfile.ZipFile(archive) as z:
            dlls=[s for s in z.namelist() if s.lower().endswith('.dll') and Path(s).parent.name.lower()=='bin' and 'alt' not in s.lower()]
            print(dlls)
            for s in dlls:
                dest=folder/Path(s).name
                dest.write_bytes(z.read(s))
                R['jit_dlls'][dest.name]=p.core.sha(dest)
            for s in z.namelist():
                if 'license' in Path(s).name.lower() and not s.endswith('/'):
                    (folder/'notices/NVIDIA'/(name+'_'+Path(s).name)).write_bytes(z.read(s))
        lib,=[folder/Path(s).name for s in dlls if 'builtin' not in s.lower()]
        # Exit the probe process before deleting the staging tree on Windows.
        probe="""import sys,ctypes as ct
a=ct.c_int(); b=ct.c_int()
lib=ct.WinDLL(sys.argv[1])
rc=getattr(lib,sys.argv[2])(ct.byref(a),ct.byref(b))
print(sys.argv[2],rc,a.value,b.value)
sys.exit(int(rc!=0 or (a.value,b.value)!=(12,6)))"""
        subprocess.run([sys.executable,'-I','-c',probe,str(lib),api],check=True,timeout=60)
        meta['version_test']=[12,6]
    require(len(R['jit_dlls'])==3,'jit runtime count')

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
        changes=fusion28.apply(alt)
        R.update(patch=changes,gpu_executed=False,ci_commit=os.environ['GITHUB_SHA'])
        vs=p.cuda126.msvc_environment()
        cuda=p.cuda126.stage(base,R['cuda_packages'])
        compile28(cuda,alt,base,changes)
        mkl=p.check_mkl.stage(base)
        R['mkl_packages']=p.check_mkl.report['packages']
        p.inputs(folder)
        p.runtime(base,folder)
        runtime28(base,folder)
        env=p.limited_env(base)
        p.ctypes.windll.kernel32.SetErrorMode(0x8003)
        pair={}
        for label,tree in [('D',alt)]:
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
        require(b'JMS28_MODE' in built.read_bytes() and b'cufftXtSetJITCallback' in built.read_bytes() and b'JMS27_BLOCK' in built.read_bytes() and b'JMS24_SYNC' in built.read_bytes(),'controls missing')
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
            for label,name in [('D','Fusion28.exe')]:
                pack.write(pair[label],'program/'+name)
            for f in ('LICENSE','ReadMe.txt'):pack.write(root/f,'notices/'+f)
            for nf in [base/'notices',folder/'notices']:
                for path in nf.rglob('*'):
                    if path.is_file() and path.suffix.lower() in ('.txt','.rtf','.pdf','.html','.md'):
                        key='notices/'+path.relative_to(nf).as_posix()
                        if key not in pack.namelist():pack.write(path,key)
            pack.write(project.parent/'prm_main.display.cpp','source/generated/prm_main.display.cpp')
            for f in changes:pack.write(alt/f,'source/D/'+f)
            for name in R['jit_dlls']:pack.write(folder/name,'program/'+name)
        R['payload']=p.core.sha(bundle)
        ssl=shutil.which('openssl.exe') or str(Path(os.environ['ProgramFiles'])/'Git/usr/bin/openssl.exe')
        subprocess.run([ssl,'cms','-encrypt','-binary','-aes-256-cbc','-in',bundle,'-outform','DER',
                        '-out',OUT/'pair.cms',HERE/'recipient28.pem'],check=True,timeout=120)
        sealed=(OUT/'pair.cms').read_bytes()
        R['sealed']=p.core.sha(OUT/'pair.cms')
        size=18*1024*1024
        require(len(sealed)<size*6,'too many parts')
        for i,j in enumerate(range(0,len(sealed),size)):
            Path('seal'+str(i)+'.part').write_bytes(sealed[j:j+size])
        (OUT/'pair.cms').unlink()
        R['status']='passed'
if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    try:main()
    finally:
        (OUT/'report.json').write_text(json.dumps(R,indent=2),encoding='ascii')
        print('Step28 report SHA256',p.core.sha(OUT/'report.json'))
