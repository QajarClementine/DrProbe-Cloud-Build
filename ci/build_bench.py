"""Link the pinned JMSBench1 sources with a fresh, unedited Release core."""
from pathlib import Path
import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import tempfile
import time
import xml.etree.ElementTree as ET
import zipfile

import build_core as core
import check_mkl
import cuda126
from cuda126 import capture, require

OUT = Path.cwd() / "bench-evidence"
R = core.REPORT
LAST_LIBRARY = "8402a07d9796b1d57135dcd5035aff65cedb39e55a36bf1232785f6784451841"
ORIGINAL = "640f91d44f04cecbadd880dc9aa2dde79fceb4511edc8763cc93839f1a3297ac"


def retarget(root, cuda, mkl, sdk):
    d = root / "test/JMSBench1"
    original = d / "JMSBench1.vcxproj"
    require(core.sha(original) == ORIGINAL, "Unexpected bench project")
    text = original.read_text(encoding="utf-8-sig")
    xml = ET.fromstring(text)
    sources = [e.attrib['Include'] for e in xml.iter()
               if e.tag.endswith("}ClCompile") and 'Include' in e.attrib]
    require(len(sources) == 12 and all((d/s).is_file() for s in sources), "Source list")
    # The pinned library has retired GetGPUCores. Its only bench use prints
    # GPU attributes. Omit that one diagnostic and its local variables in a
    # generated translation unit. Keep the original lines and hashes auditable.
    source = d / "prm_main.cpp"
    require(core.sha(source) == "564b7e38dd4a5bf5033700156e60dc59d113ccdc6fb76ebe80e74f019edd0189",
            "Unexpected prm_main.cpp")
    lines = source.read_bytes().splitlines(keepends=True)
    omitted = [54, 57, 61, 62, 63]
    require(b"GetGPUCores" in lines[56] and all(
        any(w in lines[i-1] for w in (b"nMultiProc", b"nCores", b"nThrPProc")) for i in omitted),
        "Unexpected diagnostic call site")
    for i in omitted:
        lines[i-1] = b"\n"
    adapted = d / "prm_main.display.cpp"
    adapted.write_bytes(b"".join(lines))
    text = text.replace('Include="prm_main.cpp"', 'Include="prm_main.display.cpp"')
    sources[sources.index("prm_main.cpp")] = adapted.name
    R["display_compat"] = dict(original=core.sha(source), compiled=core.sha(adapted),
                               omitted_lines=omitted, reason="GetGPUCores retired; display only")
    # Retarget the Release|x64 group only, in a generated sibling project.
    text = text.replace(">10.0.17763.0<", ">" + sdk + "<")
    groups = re.compile(r'<(PropertyGroup|ItemDefinitionGroup) Condition="[^"]*Release\|x64[^"]*"[^>]*>.*?</\1>', re.S)
    def adapt(match):
        s = match.group().replace(">v141<", ">v143<")
        inc = ";".join(str(p) for p in (root / "src/fftw/include", root / "src",
                                        cuda / "include", mkl / "include"))
        libs = ";".join(str(p) for p in (root / "x64/Release", cuda / "lib/x64"))
        for tag, paths in [('AdditionalIncludeDirectories', inc),
                           ('AdditionalLibraryDirectories', libs)]:
            s = re.sub(f"<{tag}>[^<]*</{tag}>", lambda _: f"<{tag}>{paths}</{tag}>", s)
        s = s.replace("</ClCompile>", "<LanguageStandard>stdcpp17</LanguageStandard></ClCompile>")
        return s.replace("</Link>", "<GenerateMapFile>true</GenerateMapFile></Link>")
    updated, n = groups.subn(adapt, text)
    require(n == 3 and ">v143<" in updated and "<GenerateMapFile>" in updated, "Project layout")
    ET.fromstring(updated)
    dst = d / "JMSBench1.v143.vcxproj"
    dst.write_text(updated, encoding="utf-8")
    R.update(bench_original=ORIGINAL, generated_project=core.sha(dst), bench_sources=sources,
             bench_toolset="v143", bench_sdk=sdk, cpp="C++17", bench_ok=False, executed=False)
    return dst


def link(project):
    logfile = OUT / "bench.log"
    cmd = [R["command"][0], project.name, "/nologo", "/t:Build", "/m:1", "/nr:false", "/v:normal",
           "/p:Configuration=Release", "/p:Platform=x64", "/p:PreferredToolArchitecture=x64",
           "/p:TargetName=JMSBench1"]
    R["bench_command"] = cmd
    print("Bench command", subprocess.list2cmdline(cmd))
    start = time.monotonic()
    with logfile.open("wb") as f:
        rc = subprocess.run(cmd, cwd=project.parent, stdout=f, stderr=subprocess.STDOUT, timeout=420)
    log = logfile.read_text(encoding="utf-8-sig", errors="replace")
    diag = [s.strip() for s in log.splitlines()
            if re.search(r"\b(error|warning)\b\s*[\w-]*\s*:", s, re.I)]
    diag = list(dict.fromkeys(diag))
    errors = [s for s in diag if re.search(r"\berror\b", s, re.I)]
    R.update(bench_seconds=round(time.monotonic()-start, 3), bench_returncode=rc.returncode,
             bench_diagnostics=diag, bench_first_error=errors[0] if errors else None)
    print("Bench seconds", R["bench_seconds"], "exit", rc.returncode)
    for s in diag[:20]:
        print(s[:550])
    if rc.returncode:
        print("First error", R["bench_first_error"])
        print(log[-2200:])
        raise RuntimeError("JMSBench1 build failed")
    folder = project.parent / "x64/Release"
    require(all((folder / Path(s).with_suffix(".obj")).is_file() for s in R['bench_sources']),
            "Check compiled bench object list")
    exe = folder / "JMSBench1.exe"
    R["bench_ok"] = exe.is_file()
    R["exe"] = dict(filename=exe.name, bytes=exe.stat().st_size, sha256=core.sha(exe))
    print("Output", R["exe"])
    return exe


def inspect(exe):
    with exe.open("rb") as f:
        require(f.read(2) == b"MZ", "Missing MZ")
        f.seek(60)
        f.seek(struct.unpack("<I", f.read(4))[0])
        require(f.read(6) == b"PE\x00\x00\x64\x86", "Not x64")
        f.seek(18, 1)
        require(f.read(2) == b"\x0b\x02", "Not PE32+")
        f.seek(66, 1)
        require(f.read(2) == b"\x03\x00", "Not a console program")
    deps = capture(["dumpbin.exe", "/nologo", "/dependents", exe])
    (OUT / "dependents.txt").write_text(deps, encoding="utf-8")
    dlls = re.findall(r"^\s*([\w.-]+\.dll)\s*$", deps, re.M | re.I)
    imports = capture(["dumpbin.exe", "/nologo", "/imports", exe])
    (OUT / "imports.txt").write_text(imports, encoding="utf-8")
    funcs = sorted(set(re.findall(r"\bcufft\w+", imports)))
    maps = list(exe.parent.glob("*.map"))
    require(len(maps) == 1, "Expected a single linker map")
    text = maps[0].read_text(errors="replace")
    hits = {s: next((line.strip() for line in text.splitlines() if s in line), None)
            for s in ["CPUMultislice", "GPUMultislice", "InitCore", "mainCRTStartup"]}
    (OUT / "link-evidence.txt").write_text("\n".join(x for x in hits.values() if x), encoding="utf-8")
    R.update(direct_dlls=dlls, cufft_names=funcs, map_hits=hits, machine="AMD64 PE32+ console")
    print("Direct DLLs", dlls, "cuFFT", funcs)
    print("Linker map", hits)
    require("cufft64_11.dll" in [s.lower() for s in dlls], "Verify cuFFT runtime name")
    require(all(hits.values()), "Check map for entry points")
    R["inspected"] = True


def save_bundle(base, root, exe):
    bundle = base / "JMSBench1.zip"
    with zipfile.ZipFile(bundle, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        z.write(exe, exe.name)
        for s in ["LICENSE", "ReadMe.txt", "src/JMultiSliceLib.h"]:
            z.write(root / s, "upstream/" + s)
        z.write(root / "test/JMSBench1/prm_main.display.cpp", "compat/prm_main.display.cpp")
        for p in OUT.iterdir():
            if p.is_file():
                z.write(p, "build/" + p.name)
        z.writestr("build/bench.json", json.dumps(R, indent=2))
        for p in (base / "notices").rglob("*"):
            if p.is_file() and p.suffix.lower() in (".txt", ".rtf", ".md", ".pdf", ".html"):
                z.write(p, "notices/" + p.relative_to(base / "notices").as_posix())
        z.writestr("README.txt", "JMSBench1 Release x64, build verification only. Not run.\n"
                   "Requires the NVIDIA cuFFT runtime (see build/dependents.txt), not bundled.\n"
                   "Example change: omit obsolete GetGPUCores diagnostics. See compat/ and build/bench.json.\n"
                   "Keep separate from Dr. Probe GUI. No sample data included.\n"
                   "Sources: " + core.URL + "\nBuild scripts: https://github.com/QajarClementine/"
                   "DrProbe-Cloud-Build/tree/" + R["ci_commit"] + "\n")
    sealed = Path.cwd() / "bench.cms"
    cert = Path(__file__).parent / "core/recipient.pem"
    ssl = shutil.which("openssl.exe") or str(Path(os.environ["ProgramFiles"]) / "Git/usr/bin/openssl.exe")
    subprocess.run([ssl, "cms", "-encrypt", "-binary", "-aes-256-cbc", "-in", bundle,
                    "-outform", "DER", "-out", sealed, cert], check=True, timeout=90)
    R.update(package_sha256=core.sha(bundle), sealed_sha256=core.sha(sealed),
             package_bytes=bundle.stat().st_size)
    print("Private transfer", R["package_bytes"], R["package_sha256"])


def main():
    require(os.environ.get("PROBE_RUNNER") == "github-hosted", "Hosted runner only")
    core.OUT = OUT
    with tempfile.TemporaryDirectory(dir=os.environ["RUNNER_TEMP"]) as tmp:
        base = Path(tmp)
        root, before = core.checkout(base)
        vs = cuda126.msvc_environment()
        cuda = cuda126.stage(base, R["cuda_packages"])
        mkl = check_mkl.stage(base)
        R["mkl_packages"] = check_mkl.report["packages"]
        try:
            project = retarget(root, cuda, mkl, os.environ["WindowsSDKVersion"].strip("\\/"))
            lib = core.build(vs, cuda, root)
            R["core_sha256"] = core.sha(lib)
            R["same_binary_as_step16"] = R["core_sha256"] == LAST_LIBRARY
            print("Core SHA256", R["core_sha256"], "same bytes as previous:", R["same_binary_as_step16"])
            exe = link(project)
            require(core.sha(lib) == R["core_sha256"], "Library changed")
        finally:
            core.verify_inputs(root, before)
        try:
            inspect(exe)
        finally:
            save_bundle(base, root, exe)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    try:
        main()
    finally:
        data = (json.dumps(R, indent=2) + "\n").encode()
        (OUT / "bench.json").write_bytes(data)
        print("Bench report SHA256", hashlib.sha256(data).hexdigest())
