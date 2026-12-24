"""Compile and inspect test files. No GPU code or generated executable is run."""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import struct
import tempfile
import traceback

from cuda126 import LOCK, build_customizations, capture, msvc_environment, require, stage

env = os.environ
report = {
    "commit": env["GITHUB_SHA"], "run_id": env["GITHUB_RUN_ID"],
    "attempt": env["GITHUB_RUN_ATTEMPT"], "image": env.get("ImageVersion"),
    "release": LOCK["release"], "verified_packages": {}, "results": {},
    "gpu_executed": False, "executables_run": False,
}


def inspect_exe(path):
    data = path.read_bytes()
    pe = struct.unpack_from("<I", data, 60)[0]
    require(data[:2] == b"MZ" and data[pe:pe + 6] == b"PE\0\0\x64\x86", "expected x64 PE")
    imports = capture(["dumpbin", "/nologo", "/imports", path])
    symbols = ["cufft64_11.dll", "cufftPlan2d", "cufftExecC2C", "cufftDestroy"]
    for sym in symbols:
        require(sym.lower() in imports.lower(), f"import missing: {sym}")
    require("cudart64_" not in imports.lower(), "unexpected shared CUDA runtime")
    return {"file": path.name, "size": len(data), "arch": "x64", "imports_checked": symbols,
            "sha256": hashlib.sha256(data).hexdigest()}


def compile_cubin():
    path = Path("probe.cubin")
    capture(["nvcc", "-std=c++17", "-arch=sm_89", "--cubin", "probe.cu", "-o", path])
    data = path.read_bytes()
    require(data[:4] == b"\x7fELF" and data[4:6] == b"\x02\x01", "expected ELF64 LE")
    require(struct.unpack_from("<H", data, 18)[0] == 190, "expected a CUDA ELF")
    arch = struct.unpack_from("<I", data, 48)[0] & 0xff
    require(arch == 89 and b"fill_probe" in data, "sm_89 kernel not found")
    return {"arch": f"sm_{arch}", "size": len(data), "kernel": "fill_probe",
            "sha256": hashlib.sha256(data).hexdigest()}


def compile_direct(cuda):
    log = capture(["nvcc", "-std=c++17", "-arch=sm_89", "-Xcompiler=/MT", "--cudart=static",
                   "probe.cu", "-o", "direct.exe", "-L", cuda / "lib/x64", "-lcufft"])
    if log:
        print(log[:1500])
    require("D9002" not in log, "Ignored compiler option in direct NVCC build")
    return inspect_exe(Path("direct.exe"))


def compile_project(vs, cuda):
    msbuild = vs / "MSBuild/Current/Bin/amd64/MSBuild.exe"
    with build_customizations(vs, cuda):
        log = capture([msbuild, "probe.vcxproj", "/nologo", "/nr:false", "/v:normal",
                       "/p:Configuration=Release", "/p:Platform=x64", "/p:PreferredToolArchitecture=x64",
                       f"/p:CudaToolkitCustomDir={cuda}"])
        for line in log.splitlines():
            if any(s in line.lower() for s in ("nvcc.exe", "v143 ", "warning", "error", "probe.exe")):
                print(line.strip()[:1800])
        require("sm_89" in log and "nvcc.exe" in log.lower(), "missing MSBuild NVCC trace")
        require("--std=c++17" in log and "D9002" not in log, "Check NVCC language option")
        require("allow-unsupported-compiler" not in log, "unexpected compiler override")
        return inspect_exe(Path("out/msbuild-probe.exe"))


def test(name, func):
    try:
        result = func()
        report["results"][name] = {"ok": True, **result}
        print(name, "PASS", result)
    except Exception as ex:
        traceback.print_exc()
        report["results"][name] = {"ok": False, "error": str(ex)[:900]}


def main():
    require(env.get("PROBE_RUNNER") == "github-hosted", "Hosted Windows runner only")
    vs = msvc_environment()
    report["toolset"] = env["VCToolsVersion"]
    report["sdk"] = env["WindowsSDKVersion"].rstrip("\\")
    banner = capture(["cl.exe", "/?"])
    version = re.search(r"\b19\.\d+\.\d+(?:\.\d+)?\b", banner)
    require(version, "Cannot parse MSVC version")
    report["msvc"] = version[0]
    print("Compiler:", report["msvc"], "toolset:", report["toolset"], "SDK:", report["sdk"])
    with tempfile.TemporaryDirectory(dir=env["RUNNER_TEMP"]) as tmp:
        base = Path(tmp)
        cuda = stage(base, report["verified_packages"])
        report["archive_bytes"] = sum(p["bytes"] for p in LOCK["packages"].values())
        banner = capture(["nvcc", "--version"])
        print(banner)
        require("V12.6.85" in banner, "Wrong NVCC build")
        report["nvcc"] = "12.6.85"
        shutil.copytree(Path(__file__).parent / "probe", base / "probe")
        cwd = Path.cwd()
        try:
            os.chdir(base / "probe")
            test("cubin", compile_cubin)
            test("nvcc_link", lambda: compile_direct(cuda))
            test("msbuild_link", lambda: compile_project(vs, cuda))
        finally:
            os.chdir(cwd)
    require(all(item["ok"] for item in report["results"].values()), "One or more probes failed")


if __name__ == "__main__":
    try:
        main()
    finally:
        payload = (json.dumps(report, indent=2) + "\n").encode()
        Path("cuda-check.json").write_bytes(payload)
        print("Report SHA256", hashlib.sha256(payload).hexdigest())
