"""CPU smoke test of the Release executable with a private cuFFT redistributable."""
import ctypes
import hashlib
import json
import math
import os
import re
import shutil
import struct
import subprocess
import tempfile
import time
import zipfile
from pathlib import Path

import build_bench as bench
import build_core as core
import check_mkl
import cuda126
from cuda126 import capture, require

HERE = Path(__file__).resolve().parent
OUT = Path.cwd() / "cpu-evidence"
R = core.REPORT
R.update(executed=False, portable_ok=False, tests={})
REDIST = "https://developer.download.nvidia.com/compute/cuda/redist/"
DLL = "cufft64_11.dll"
EXE = "JMSBench1.exe"
RUNTIME = dict(url=REDIST + "libcufft/windows-x86_64/libcufft-windows-x86_64-11.3.0.4-archive.zip",
               bytes=197843242, sha256="7b3c75e90a907b3a2d215f7c846d67b684c6ddb76369d1bced67d2cdd411014b")
README = "JMSBench1  Windows x64  CPU \u6700\u5c0f\u81ea\u68c0\n\n1. \u5b8c\u6574\u89e3\u538b\u5230\u4e00\u4e2a\u53ef\u5199\u7684\u72ec\u7acb\u76ee\u5f55\uff0c\u4f8b\u5982 D:\\JMS18\u3002\u8bf7\u52ff\u8986\u76d6 Dr. Probe \u7684\u5b89\u88c5\u76ee\u5f55\u6216\u5df2\u6709\u7ed3\u679c\u3002\n2. \u53cc\u51fb run_cpu.cmd\u3002\u65e0\u9700\u7ba1\u7406\u5458\u6743\u9650\u3001PowerShell\u3001Python\u3001CUDA \u5f00\u53d1\u5de5\u5177\u6216\u7f51\u7edc\u3002\n3. \u6bcf\u6b21\u521b\u5efa\u65b0\u7684 cpu_\u6570\u5b57_\u6570\u5b57 \u5b50\u76ee\u5f55\u3002cpu.log \u4fdd\u5b58\u8f93\u51fa\uff0cmini_HAADF.bin \u4e3a 8 \u5217 \u00d7 6 \u884c\u7684\u5c0f\u7aef float32\uff0c192 \u5b57\u8282\uff0c\u65e0\u6587\u4ef6\u5934\uff0cx \u65b9\u5411\u4f18\u5148\u3002\u542f\u52a8\u5668\u53ea\u6838\u5bf9\u9000\u51fa\u7801\u548c\u6587\u4ef6\u957f\u5ea6\u3002reference \u4e0b\u4e3a\u4e91\u7aef\u8fd0\u884c\u8bb0\u5f55\u53ca\u53c2\u8003\u7ed3\u679c\uff0c\u53ef\u72ec\u7acb\u6838\u5bf9\u3002\n4. \u624b\u52a8\u8fd0\u884c\u53ef\u5728\u7a7a\u76ee\u5f55\u590d\u5236 mini.cel \u548c cpu.txt\uff0c\u7136\u540e\u6267\u884c\u8def\u5f84\u6307\u5411\u672c\u5305\u7684 JMSBench1.exe -c cpu.txt\u3002\u76f4\u63a5\u8fd0\u884c\u4f1a\u4f7f\u7528\u56fa\u5b9a\u6587\u4ef6\u540d\u5199\u7ed3\u679c\u3002\u5efa\u8bae\u4f7f\u7528\u4e0a\u9762\u7684\u542f\u52a8\u5668\u3002\n5. \u63a7\u5236\u6587\u4ef6\u4e3a JMSBench1 \u6587\u672c\u8bed\u6cd5\u3002\u8fd9\u91cc\u6ca1\u6709\u9a8c\u8bc1 GUI \u7684\u53c2\u6570\u6587\u4ef6\u517c\u5bb9\u6027\u3002\n\n\u7b97\u4f8b\u6765\u81ea\u4eba\u5de5\u6784\u9020\u7684\u7406\u60f3 SrTiO3 \u4e94\u539f\u5b50\u6676\u80de\uff0c\u539a 0.3905 nm\uff0c\u5206\u6210\u4e24\u5c42\u3002300 kV\uff0c\u4f1a\u805a\u534a\u89d2 18 mrad\uff0cHAADF 90 \u5230 370 mrad\u3002256 \u00d7 256 \u6ce2\u51fd\u6570\u7f51\u683c\uff0c8 \u00d7 6 \u626b\u63cf\uff0c\u540d\u4e49\u6b65\u957f 0.0488125 nm\uff0c\u8d77\u70b9 (0,0)\uff0c\u53f3\u7aef\u70b9\u4e0e\u4e0b\u7aef\u70b9\u4e0d\u53d6\u3002\u6bcf\u4f4d\u7f6e\u4e00\u6b21\uff0c\u65e0\u70ed\u632f\u52a8\u6216\u5438\u6536\u3002\u539f\u59cb\u6587\u4ef6\u662f\u793a\u4f8b\u6309\u8ba1\u7b97\u6743\u91cd\u5904\u7406\u540e\u7684\u63a2\u6d4b\u5f3a\u5ea6\uff0c\u65e0\u663e\u793a\u62c9\u4f38\u3002\u6b64\u4f8b\u53ea\u68c0\u9a8c\u7a0b\u5e8f\u548c\u6570\u636e\u901a\u8def\uff0c\u4e0d\u80fd\u4ee3\u66ff EuCd2P2 \u57fa\u51c6\u3002\n\u8fd0\u884c\u524d\u7a0b\u5e8f\u4f1a\u67e5\u8be2 CUDA \u8bbe\u5907\u3002\u4e91\u7aef\u65e0 NVIDIA \u9a71\u52a8\u65f6\u53ef\u80fd\u5148\u6253\u5370 GetGPUNum \u67e5\u8be2\u5931\u8d25\u3002\u8bf7\u7ed3\u5408 CPU \u6a21\u5f0f\u3001\u6700\u7ec8\u9000\u51fa\u7801\u548c\u7ed3\u679c\u68c0\u67e5\uff0c\u4e0d\u8981\u5ffd\u7565\u5176\u4ed6\u9519\u8bef\u3002\n\u82e5\u8981\u68c0\u67e5\u5207\u7247\u5f80\u8fd4\uff0c\u5728\u65b0\u7684\u7a7a\u76ee\u5f55\u4e2d\u590d\u5236 mini.cel\u3001make_slices.txt \u4e0e replay.txt\uff0c\u4f9d\u6b21\u7528\u672c\u5305\u7684 JMSBench1.exe -c make_slices.txt \u548c JMSBench1.exe -c replay.txt\u3002\u751f\u6210\u7684\u5207\u7247\u53ea\u7528\u4e8e\u6b64\u4f8b\u3002\n\u539f\u59cb\u8ba1\u7b97\u6838\u5fc3\u6765\u81ea\u56fa\u5b9a\u63d0\u4ea4 079ff30ac9b3c7414e34c1964b4295ca5ad7836c\u3002\u793a\u4f8b\u6cbf\u7528\u7b2c17\u6b65\u8bbe\u5907\u4fe1\u606f\u663e\u793a\u517c\u5bb9\u5904\u7406\uff0c\u8be6\u89c1 compat\u3002\u8be5\u5305\u6ca1\u6709\u6d4b\u8bd5 GPU \u4f20\u64ad\u3002\u8bf7\u4fdd\u7559\u5404\u81ea\u7684\u8bb8\u53ef\u6587\u4ef6\u3002\n"


def put(path, text, encoding="ascii"):
    path.write_bytes(text.replace("\r\n", "\n").replace("\n", "\r\n").encode(encoding))


def runtime(base, folder):
    archive = cuda126.download("cuFFT Windows 11.3.0.4", RUNTIME, base)
    licenses = folder / "notices/NVIDIA"
    licenses.mkdir(parents=True)
    with zipfile.ZipFile(archive) as z:
        member, = [s for s in z.namelist() if s.lower().endswith("/bin/"+DLL)]
        with z.open(member) as src, (folder/DLL).open("wb") as dst:
            shutil.copyfileobj(src, dst, 1024*1024)
        for s in z.namelist():
            if "license" in Path(s).name.lower() and not s.endswith("/"):
                (licenses/Path(s).name).write_bytes(z.read(s))
    if not list(licenses.iterdir()):
        with core.urllib.request.urlopen(REDIST + "libcufft/LICENSE.txt", timeout=30) as h:
            license_text = h.read()
        require(b"NVIDIA" in license_text and len(license_text)>1000, "No NVIDIA notice")
        (licenses/"LICENSE.txt").write_bytes(license_text)
    dll = folder/DLL
    R["runtime"] = dict(manifest=REDIST+"redistrib_12.6.3.json", archive=RUNTIME,
                        member=member, sha256=core.sha(dll), bytes=dll.stat().st_size)
    print("DLL verified", R["runtime"])


def inputs(folder):
    for name in ("mini.cel", "cpu.txt", "run_cpu.cmd"):
        put(folder/name, (HERE/"mini"/name).read_text(encoding="ascii"))
    control = (folder/"cpu.txt").read_text()
    put(folder/"make_slices.txt", control.replace("set_slc_save\n0",
        "set_slc_save\n1\nset_slc_file_name\n'STO_test'").replace("'mini'", "'write'"))
    replay = control[:control.index("set_sample_input_form")] + (
        "set_sample_input_form\n2\nset_slc_num\n2\nset_slc_file_name\n'STO_test'\n"
    ) + control[control.index("set_sample_thickness_max"):]
    put(folder/"replay.txt", replay.replace("'mini'", "'replay'"))
    put(folder/"README_CN.txt", README, "utf-8-sig")


def limited_env(tmp):
    env = {k: os.environ[k] for k in ("SystemRoot", "WINDIR", "COMSPEC", "PATHEXT",
           "NUMBER_OF_PROCESSORS", "PROCESSOR_ARCHITECTURE", "USERPROFILE") if k in os.environ}
    win = Path(env["SystemRoot"])
    env.update(PATH=str(win/"System32")+";"+str(win), TEMP=str(tmp), TMP=str(tmp))
    return env


def execute(label, args, where, env):
    t = time.perf_counter()
    with (OUT/(label+".log")).open("wb") as f:
        cp = subprocess.run(args, cwd=where, env=env, stdin=subprocess.DEVNULL,
                            stdout=f, stderr=subprocess.STDOUT, timeout=90)
    seconds = round(time.perf_counter()-t, 6)
    txt = (OUT/(label+".log")).read_text(encoding="utf8", errors="replace")
    banner = "JMSBench1 - version" in txt
    R["tests"][label] = dict(exit_code=cp.returncode, seconds=seconds, banner=banner,
        cpu="Single thread CPU calculations." in txt, done="Multislice calculation finished" in txt)
    R["executed"] |= banner
    print("Run", label, R["tests"][label])
    if cp.returncode or not banner:
        print(txt[-2200:])
    return txt


def validate(label, text, raw):
    test = R["tests"][label]
    require(test["exit_code"] == 0 and test["banner"] and test["cpu"] and test["done"],
            label+" failed startup, CPU selection or propagation")
    require("Total time elapsed:" in text and "Interactive control input" not in text, "Control or finish")
    data = raw.read_bytes()
    require(len(data) == 192, "Expected 8 x 6 float32")
    values = struct.unpack("<48f", data)
    require(all(math.isfinite(v) for v in values), "Nonfinite intensity")
    test.update(bytes=len(data), sha256=core.sha(raw), minimum=min(values), maximum=max(values),
                total=math.fsum(values), zero_count=values.count(0.0))
    (OUT/(label+".bin")).write_bytes(data)
    print("Image", label, test)
    require(max(values)>min(values)>0, "Blank, nonpositive or constant image")
    return values


def compare(key, a, b):
    diff = [x-y for x,y in zip(a,b)]
    m = max(map(abs,diff))
    rel = math.sqrt(math.fsum(d*d for d in diff)/math.fsum(x*x for x in a))
    R[key] = dict(max_abs=m, relative_l2=rel)
    print("Compare", key, R[key])
    require(rel <= 1e-5 and m <= 1e-5*max(a), key+" difference")


def smoke(base, folder):
    # Keep only the two PE files and example inputs in a new directory.
    env = limited_env(base)
    R["run_path"] = env["PATH"]
    tmp = base/"Extracted CPU test"
    tmp.mkdir()
    for p in folder.iterdir():
        if p.is_file():
            shutil.copy2(p, tmp/p.name)
    require({p.name for p in tmp.iterdir() if p.suffix in (".exe", ".dll")} == {EXE,DLL},
            "Unexpected binary set")
    require(core.sha(tmp/DLL)==R["runtime"]["sha256"] and core.sha(tmp/EXE)==R["exe"]["sha256"],
            "Copy verification")
    # Suppress Windows loader pop-ups on the CI runner. Return the real error code.
    ctypes.windll.kernel32.SetErrorMode(0x0001 | 0x0002 | 0x8000)
    txt = execute("cpu", [env["COMSPEC"], "/d", "/c", "run_cpu.cmd", "--ci"], tmp, env)
    work, = [p for p in tmp.glob("cpu_*") if p.is_dir()]
    a = validate("cpu", txt, work/"mini_HAADF.bin")
    require(re.search(r"number of atoms:\s*5\b", txt) and "256 x 256 pixels" in txt,
            "Check CEL atom count and grid")
    direct = [str(tmp/EXE), "-c"]
    for name,ctrl,prefix in [("repeat","cpu.txt","mini"), ("write","make_slices.txt","write"),
                             ("replay","replay.txt","replay")]:
        raw = tmp/(prefix+"_HAADF.bin")
        require(not raw.exists(), "Stale result")
        txt = execute(name, direct+[ctrl], tmp, env)
        other = validate(name,txt,raw)
        compare(name+"_vs_cpu",a,other)
        if name == "write":
            files = sorted(tmp.glob("STO_test_*.sli"))
            require(len(files)==2, "Two slices expected")
            R["slices"] = {p.name:dict(bytes=p.stat().st_size,sha256=core.sha(p)) for p in files}
    require("found 2 slice files" in txt, "Replay did not load both slices")
    R["portable_ok"] = True


def pack(base, root, folder):
    (folder/"compat").mkdir()
    shutil.copy2(root/"test/JMSBench1/prm_main.display.cpp", folder/"compat")
    for name in ("LICENSE", "ReadMe.txt", "src/JMultiSliceLib.h"):
        dest = folder/"notices/upstream"/name
        dest.parent.mkdir(exist_ok=True, parents=True)
        shutil.copy2(root/name, dest)
    for p in (base/"notices").rglob("*"):
        if p.is_file() and p.suffix.lower() in (".txt",".rtf",".pdf",".html",".md"):
            dest = folder/"notices/Intel"/p.relative_to(base/"notices")
            dest.parent.mkdir(exist_ok=True, parents=True)
            shutil.copy2(p, dest)
    report = folder/"reference"
    shutil.copytree(OUT,report)
    (report/"results.json").write_text(json.dumps(R, indent=2),encoding="ascii")
    put(folder/"SOURCES.txt", "Upstream: "+core.URL+"\nBuild and inputs: https://github.com/"
        "QajarClementine/DrProbe-Cloud-Build/tree/"+R["ci_commit"]+"\ncuFFT: "+RUNTIME["url"]+"\n")
    manifest = "".join(core.sha(p)+"  "+p.relative_to(folder).as_posix()+"\n"
                       for p in sorted(folder.rglob("*")) if p.is_file())
    put(folder/"SHA256SUMS.txt", manifest)
    bundle = base/"portable.zip"
    with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for p in sorted(folder.rglob("*")):
            if p.is_file():
                z.write(p,p.relative_to(folder).as_posix())
    sealed = base/"delivery.cms"
    ssl = shutil.which("openssl.exe") or str(Path(os.environ["ProgramFiles"])/"Git/usr/bin/openssl.exe")
    subprocess.run([ssl,"cms","-encrypt","-binary","-aes-256-cbc","-in",bundle,"-outform",
                    "DER","-out",sealed,HERE/"core/recipient.pem"],check=True,timeout=100)
    parts = Path.cwd()/"cpu-transfer"
    parts.mkdir(exist_ok=True)
    R.update(package_sha256=core.sha(bundle),package_bytes=bundle.stat().st_size,parts=[])
    with sealed.open("rb") as stream:
        while block := stream.read(40*1024**2):
            name = "part-%02d" % (1+len(R["parts"]))
            (parts/name).write_bytes(block)
            R["parts"].append(dict(name=name,bytes=len(block),sha256=hashlib.sha256(block).hexdigest()))
    print("Private transfer", R["package_bytes"],"bytes",len(R["parts"]),"parts",R["package_sha256"])
    require(0<len(R["parts"])<=6, "Transfer size")


def main():
    require(os.environ.get("PROBE_RUNNER")=="github-hosted", "Hosted Windows runner only")
    core.OUT = bench.OUT = OUT
    with tempfile.TemporaryDirectory(dir=os.environ["RUNNER_TEMP"]) as tmp:
        base = Path(tmp)
        folder = base/"portable"
        folder.mkdir()
        root, before = core.checkout(base)
        inputs(folder)
        runtime(base,folder)
        vs = cuda126.msvc_environment()
        cuda = cuda126.stage(base, R["cuda_packages"])
        mkl = check_mkl.stage(base)
        R["mkl_packages"] = check_mkl.report["packages"]
        (OUT/"cufft-dependents.txt").write_text(capture(["dumpbin.exe","/nologo","/dependents",folder/DLL]))
        try:
            project = bench.retarget(root,cuda,mkl,os.environ["WindowsSDKVersion"].strip("\\/"))
            lib = core.build(vs,cuda,root)
            R["core_sha256"] = core.sha(lib)
            exe = bench.link(project)
            bench.inspect(exe)
            shutil.copy2(exe,folder/EXE)
        finally:
            core.verify_inputs(root,before)
        smoke(base,folder)
        pack(base,root,folder)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    try:
        main()
    finally:
        data = (json.dumps(R, indent=2)+"\n").encode("ascii")
        (OUT/"build.json").write_bytes(data)
        print("CPU report SHA256",hashlib.sha256(data).hexdigest())
