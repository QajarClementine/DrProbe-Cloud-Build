"""Step 26. A standalone block-size experiment built from pinned, unedited kernel bodies."""
import os,re,shutil,zipfile,json,tempfile,subprocess,hashlib
from pathlib import Path
import build_core as core
from cuda126 import msvc_environment,stage,capture,download,require
from build23 import PACKAGE
import extract26
ROOT=Path(__file__).resolve().parent
OUT=Path.cwd()/'mul26'
R=core.REPORT
def command(cmd,base,key):
    cmd=[str(x) for x in cmd]
    R.setdefault('commands',[]).append(cmd)
    print('RUN',subprocess.list2cmdline(cmd))
    p=subprocess.run(cmd,cwd=base,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=225)
    (OUT/(key+'.log')).write_bytes(p.stdout)
    txt=p.stdout.decode('utf-8','replace')
    print(txt[:1800])
    require(p.returncode==0,key+' failed with '+str(p.returncode))
    return txt
def main():
    require(os.environ.get('PROBE_RUNNER')=='github-hosted','hosted runner')
    with tempfile.TemporaryDirectory(dir=os.environ['RUNNER_TEMP']) as tmp:
        base=Path(tmp)
        root,files=core.checkout(base)
        original=(root/'src/cu/ArrayOps.cu').read_bytes()
        require(extract26.SHA(original)==extract26.UP,'pinned source')
        defs=extract26.extract(original)
        R['kernel_defs']=extract26.SHA(defs)
        require(R['kernel_defs']=='d5be820f8a37e0170a29a93a881ae918cab13b8ec4284fb5f6ab9c4c74fda2d8','definition mismatch')
        (base/'kernels26.cuh').write_bytes(defs)
        msvc_environment()
        cuda=stage(base,R['cuda_packages'])
        R.update(nvcc=capture(['nvcc.exe','--version']),toolset=os.environ['VCToolsVersion'],sdk=os.environ['WindowsSDKVersion'])
        ext=base/'activity'
        archive=download('CUPTI',PACKAGE,base)
        with zipfile.ZipFile(archive) as z:z.extractall(ext)
        inc=next(ext.rglob('cupti.h')).parent
        lib=next(ext.rglob('cupti.lib'))
        dll,=[x for x in ext.rglob('*.dll') if re.fullmatch(r'cupti(?:64[_0-9.]*)?\.dll',x.name,re.I)]
        shutil.copyfile(dll,base/dll.name)
        text=(inc/'cupti_activity.h').read_text(encoding='utf-8-sig',errors='replace')
        aliases=''
        for k,n in [('K','Kernel'),('M','Memcpy'),('S','Memset')]:
            versions=re.findall(r'\bCUpti_Activity'+n+r'(\d+)\b',text)
            aliases+=f'using {k}Record=CUpti_Activity{n}{max(map(int,versions))};\n'
        (base/'records23.h').write_text(aliases,encoding='ascii')
        (base/'stub26.cpp').write_text('void j23start(){}\nvoid j23stop(){}\n',encoding='ascii')
        for n in ('mul26.cu','activity23.cpp'):shutil.copyfile(ROOT/n,base/n)
        R.update(cupti=PACKAGE,records=aliases,gpu_executed=False,files={},dependencies={},host_only={})
        # Compile the GPU code once. The native and observed programs use this same object.
        cmd=['nvcc.exe','--use-local-env','-ccbin',Path(shutil.which('cl.exe')).parent,
            '-std=c++17','-gencode=arch=compute_89,code=sm_89','-maxrregcount=0','--machine','64',
            '-cudart','static','-DNDEBUG','-D_UNICODE','-DUNICODE','-Xcompiler','/EHsc,/W3,/nologo,/O2,/MT',
            '-Xptxas=-v','-c','mul26.cu','-o','mul26.obj']
        log=command(cmd,base,'nvcc')
        require('MulKernel' in log and 'MulScaKernel' in log and 'sm_89' in log,'kernel compilation')
        R['cuda_object']=core.sha(base/'mul26.obj')
        for exe,src in [('Mul26.exe','stub26.cpp'),('Trace26.exe','activity23.cpp')]:
            args=['cl.exe','/nologo','/EHsc','/std:c++17','/O2','/MT','/DNDEBUG','/I'+str(cuda/'include'),'/I'+str(inc),
                  src,'mul26.obj','/Fe'+exe,'/link','/LIBPATH:'+str(cuda/'lib/x64'),'/LIBPATH:'+str(lib.parent),
                  'cudart_static.lib','kernel32.lib','user32.lib','advapi32.lib','/INCREMENTAL:NO']
            command(args,base,'link_'+exe)
            dep=capture(['dumpbin.exe','/nologo','/dependents',base/exe])
            (OUT/('deps_'+exe+'.txt')).write_text(dep,encoding='utf8')
            deps=re.findall(r'^\s*([a-z0-9_.-]+\.dll)\s*$',dep,re.M|re.I)
            R['dependencies'][exe]=deps
            require((dll.name.lower() in dep.lower())==(exe=='Trace26.exe'),'CUPTI link')
            require('cudart64' not in dep.lower() and 'cufft64' not in dep.lower(),'runtime link')
            smoke=command([base/exe,'--selftest'],base,'selftest_'+exe)
            R['host_only'][exe]='HOST_ONLY PASS' in smoke
            require(R['host_only'][exe],'host self-test')
        core.verify_inputs(root,files)
        payload=base/'bundle.zip'
        with zipfile.ZipFile(payload,'w',zipfile.ZIP_DEFLATED) as z:
            for f in ['Mul26.exe','Trace26.exe',dll.name]:
                z.write(base/f,'program/'+f)
                R['files'][f]=[int((base/f).stat().st_size),core.sha(base/f)]
            for f in ('kernels26.cuh','activity23.cpp','mul26.cu','stub26.cpp','records23.h'):
                z.write(base/f,'source/'+f)
            for f in ext.rglob('*'):
                if f.is_file() and 'license' in f.name.lower():z.write(f,'notices/CUPTI/'+f.name)
        R['payload']=core.sha(payload)
        ssl=shutil.which('openssl.exe') or str(Path(os.environ['ProgramFiles'])/'Git/usr/bin/openssl.exe')
        subprocess.run([ssl,'cms','-encrypt','-binary','-aes-256-cbc','-in',payload,'-outform','DER',
                        '-out',OUT/'mul26.cms',ROOT/'recipient26.pem'],check=True,timeout=120)
        R['status']='passed'
if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    try:main()
    finally:(OUT/'report.json').write_text(json.dumps(R,indent=2),encoding='ascii')
