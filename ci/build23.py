"""Build the unedited upstream library and a CUPTI observer in the test program only."""
import os, json, shutil, zipfile, subprocess, tempfile, re
from pathlib import Path
import portable_cpu as p
from cuda126 import require
HERE=Path(__file__).resolve().parent
OUT=Path.cwd()/'profile23'
R=p.R
PACKAGE=dict(url=p.REDIST+'cuda_cupti/windows-x86_64/cuda_cupti-windows-x86_64-12.6.80-archive.zip',
             bytes=11216576,sha256='6b69bad461cd54f6555a11785b6e5878407df5bdc3caeadf2ff729cf45376128')
def observer(project,base,folder):
    d=project.parent
    archive=p.cuda126.download('CUPTI',PACKAGE,base)
    ext=base/'activity'
    with zipfile.ZipFile(archive) as z:z.extractall(ext)
    inc=next(ext.rglob('cupti.h')).parent
    lib=next(ext.rglob('cupti.lib'))
    dll,=[x for x in ext.rglob('*.dll') if re.fullmatch(r'cupti(?:64[_0-9.]*)?\.dll',x.name,re.I)]
    shutil.copyfile(dll,folder/dll.name)
    for n in ext.rglob('*'):
        if n.is_file() and 'license' in n.name.lower():
            (folder/'notices/CUPTI').mkdir(parents=True,exist_ok=True)
            shutil.copyfile(n,folder/'notices/CUPTI'/n.name)
    R['cupti']=dict(package=PACKAGE,dll=dll.name,bytes=dll.stat().st_size,sha256=p.core.sha(dll))
    print('CUPTI verified',R['cupti'])
    text=(inc/'cupti_activity.h').read_text(encoding='utf-8-sig',errors='replace')
    aliases=''
    for k,n in [('K','Kernel'),('M','Memcpy'),('S','Memset')]:
        versions=re.findall(r'\bCUpti_Activity'+n+r'(\d+)\b',text)
        aliases+=f'using {k}Record=CUpti_Activity{n}{max(map(int,versions))};\n'
    print(aliases)
    (d/'records23.h').write_text(aliases)
    shutil.copyfile(HERE/'activity23.cpp',d/'activity23.cpp')
    projecttext=project.read_text(encoding='utf8')
    projecttext=projecttext.replace('<AdditionalIncludeDirectories>','<AdditionalIncludeDirectories>'+str(inc)+';')
    projecttext=projecttext.replace('<AdditionalLibraryDirectories>','<AdditionalLibraryDirectories>'+str(lib.parent)+';')
    def unit(fn,sha,edits):
        nonlocal projecttext
        src=d/(fn+'.cpp')
        require(p.core.sha(src)==sha,fn)
        data=src.read_bytes()
        for label,anchor,where in edits:
            needle=anchor.encode()
            require(needle in data,'anchor '+anchor)
            call=('j23'+label+'();' if label in ('start','stop') else 'j23mark("'+label+'");').encode()
            data=data.replace(needle, (call+b'\n'+needle if where=='before' else needle+b'\n'+call),1)
        gen=fn+'.observe.cpp'
        (d/gen).write_bytes(b'void j23start(); void j23stop(); void j23mark(const char*);\n'+data)
        projecttext=projecttext.replace('Include="'+src.name+'"','Include="'+gen+'"')
        R['bench_sources'][R['bench_sources'].index(src.name)]=gen
    unit('JMSBench1','4f1fef1f7c1d50e7375a91fa9453d5ac6c3a3257a109337b06d9599dbb66c0b5',[
      ('start','// process command line options','before'),('output','ierr = output(&prm);','before'),
      ('stop','ierr = finish(&prm);','before')])
    unit('multislice','7643fb200c678e63e0a94bfaf14146b94b5467129ececebaa95fb4d2d137e821',[
      ('setup','cl_0 = pprm->clock.getmsec();','after'),('scan','// run the calculation by looping over scan points','before'),
      ('offset','njmserr = pw->pjms->OffsetIncomingWave(','before'),
      ('pass','njmserr = pw->pjms->GPUMultislice(0, nacc, f_wgt_cur);','before'),
      ('endpass','njmserr = pw->pjms->GPUMultislice(0, nacc, f_wgt_cur);','after'),
      ('endscan','} // scan y','after'),('endsetupscan','cl_1 = pprm->clock.getmsec();','before')])
    marker='<ClCompile Include="JMSBench1.observe.cpp" />'
    require(marker in projecttext,'project entry')
    project.write_text(projecttext.replace(marker,marker+'\n    <ClCompile Include="activity23.cpp" />'))
    R['bench_sources'].append('activity23.cpp')
    R.update(generated_project=p.core.sha(project),records=aliases)
    return dll.name

def main():
    p.OUT=p.core.OUT=p.bench.OUT=OUT
    with tempfile.TemporaryDirectory(dir=os.environ['RUNNER_TEMP']) as temp:
        base=Path(temp)
        folder=base/'portable'
        folder.mkdir()
        root,before=p.core.checkout(base)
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
        p.core.verify_inputs(root,before)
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
            pack.write(built,'program/JMS23.exe')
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
                        '-out',OUT/'observer.cms',HERE/'recipient23.pem'],check=True,timeout=120)
        R['status']='passed'
if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    try:main()
    finally:
        (OUT/'report.json').write_text(json.dumps(R,indent=2),encoding='ascii')
        print('Step23 report SHA256',p.core.sha(OUT/'report.json'))
