"""Check the portable benchmark on an ephemeral Windows CPU runner."""
import json, os, platform, shutil, tempfile, hashlib
from pathlib import Path
import bench20 as b
import portable_cpu as p

OUT = Path.cwd()/'timing-evidence'
REPORT=dict(ci_commit=os.environ['GITHUB_SHA'],run_id=os.environ['GITHUB_RUN_ID'],
            upstream=b.COMMIT,cases={},cpu_threads=2,status='incomplete',
            processor=os.environ.get('PROCESSOR_IDENTIFIER'),system=platform.platform(),
            image=os.environ.get('ImageVersion'),machine='GitHub-hosted Windows CPU only')


def main():
    b.require(os.environ.get('PROBE_RUNNER')=='github-hosted','Hosted runner required')
    p.OUT=p.core.OUT=p.bench.OUT=OUT
    with tempfile.TemporaryDirectory(dir=os.environ['RUNNER_TEMP']) as tmp:
        base=Path(tmp)
        folder=base/'portable'
        folder.mkdir()
        root,before=p.core.checkout(base)
        p.inputs(folder)
        p.runtime(base,folder)
        vs=p.cuda126.msvc_environment()
        cuda=p.cuda126.stage(base,p.R['cuda_packages'])
        mkl=p.check_mkl.stage(base)
        p.R['mkl_packages']=p.check_mkl.report['packages']
        try:
            project=p.bench.retarget(root,cuda,mkl,os.environ['WindowsSDKVersion'].strip('\\/'))
            lib=p.core.build(vs,cuda,root)
            p.R['core_sha256']=p.core.sha(lib)
            exe=p.bench.link(project)
            p.bench.inspect(exe)
            shutil.copy2(exe,folder/b.EXE)
        finally:
            p.core.verify_inputs(root,before)
        REPORT['binary_sha256']=p.core.sha(exe)
        env=p.limited_env(base)
        REPORT['logical_processors']=os.cpu_count()
        p.ctypes.windll.kernel32.SetErrorMode(0x8003)
        disabled=set()
        for case in b.CASES[:3]:
            b.run_case(folder,OUT,env,REPORT,case,('cpu',),2,timeout=165,unavailable=disabled)
            if disabled: break
        b.require(len(REPORT['cases'])==3 and all(not c['errors'] and
            c['summary'].get('cpu',{}).get('sli_ok') and c['summary']['cpu']['cel_ok']
            for c in REPORT['cases'].values()),'Inspect CPU pilot results')
        REPORT['status']='passed'


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    try:
        main()
    finally:
        (OUT/'build.json').write_text(json.dumps(p.R,indent=2),encoding='ascii')
        b.overview(REPORT,OUT)
        print('Step20 report SHA256',b.sha(OUT/'report.json'))
