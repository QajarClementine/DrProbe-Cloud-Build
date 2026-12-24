"""CPU-only oneMKL smoke test. The shared helpers do not stage CUDA."""
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import tempfile
import zipfile

from cuda126 import capture, download, msvc_environment, require

HERE = Path(__file__).resolve().parent
LOCK = json.loads((HERE / "mkl2025.lock.json").read_text(encoding="utf-8"))
LIBS = ("mkl_intel_lp64.lib", "mkl_sequential.lib", "mkl_core.lib")
GRIDS = ["17x13", "96x70", "257x193", "512x384"]
LIMIT = 1e-5  # This tests the FFT dependency only.
OUT = Path.cwd() / "mkl-report"
env = os.environ
report = {
    "run_id": env["GITHUB_RUN_ID"], "commit": env["GITHUB_SHA"],
    "attempt": env["GITHUB_RUN_ATTEMPT"], "image": env.get("ImageVersion"),
    "wheel_version": LOCK["version"], "packages": {},
    "binary_layout": "little-endian complex64 [input, F(input), B(input), B(F(input))][y][x]",
    "criteria": {"relative_l2": LIMIT, "max_abs_over_ref_peak": LIMIT, "nonfinite": 0},
    "normalization": "DFTI scales 1; divide raw B(F(input)) by width*height in double for comparison",
    "grids": {}, "passed": False,
}


def stage(base):
    root = base / "mkl"
    for name, entry in LOCK["packages"].items():
        archive = download(name, entry, base)
        report["packages"][name] = {"bytes": entry["bytes"], "sha256": entry["sha256"]}
        with zipfile.ZipFile(archive) as wheel:
            if name == "onemkl-license":
                wheel.extractall(base / "notices")
                continue
            for path in wheel.namelist():
                if ".data/data/Library/" not in path or path.endswith("/"):
                    continue
                rel = path.split(".data/data/Library/", 1)[1]
                if not (rel.startswith("include/") or rel in {"lib/" + lib for lib in LIBS}):
                    continue
                target = root / rel
                require(target.resolve().is_relative_to(root.resolve()), "Bad archive path")
                target.parent.mkdir(parents=True, exist_ok=True)
                with wheel.open(path) as src, target.open("xb") as dst:
                    shutil.copyfileobj(src, dst, length=1024*1024)
    for item in ["include/mkl.h", "include/mkl_dfti.h", *("lib/" + lib for lib in LIBS)]:
        require((root / item).is_file(), f"Missing required file {item}")
    env["MKL_ROOT25"] = str(root)
    return root


def build(base, root):
    src = HERE / "mkl" / "fft.cpp"
    exe = base / "fft.exe"
    flags = ["/nologo", "/std:c++17", "/EHsc", "/O2", "/fp:precise", "/MT", "/DNOMINMAX"]
    report["cl_flags"] = flags
    print("Compile:", capture(["cl.exe", *flags, "/c", "/I" + str(root/"include"), src], cwd=base))
    libraries = [root / "lib" / name for name in LIBS]
    trace = capture(["link.exe", "/nologo", "/MACHINE:X64", "/INCREMENTAL:NO", "/VERBOSE:LIB",
                     "/MAP:fft.map", "/OUT:fft.exe", "fft.obj", *libraries, "kernel32.lib", "user32.lib",
                     "advapi32.lib"], cwd=base)
    symbols = (base / "fft.map").read_text(errors="replace")
    evidence = {}
    for name in LIBS:
        stem = Path(name).stem
        members = [s.strip().split()[-1] for s in symbols.splitlines()
                   if re.search(re.escape(stem) + r"(?:\.lib)?:", s, re.I)]
        loaded = [s.strip().lower().split(name,1)[-1][:120] for s in trace.splitlines()
                  if name + "(" in s.lower() and "loaded" in s.lower()]
        evidence[name] = {"map_entries": len(members), "loaded_objects": len(loaded),
                          "example": (members or loaded or [None])[0]}
        print("Static link", name, evidence[name])
    report["archive_evidence"] = evidence
    deps = capture(["dumpbin", "/nologo", "/dependents", exe], cwd=base)
    dlls = sorted(set(re.findall(r"(?im)^\s*([a-z0-9_.-]+\.dll)\s*$", deps)))
    print("Direct DLL imports:", dlls)
    report["direct_dlls"] = dlls
    require(dlls and not any(re.search(r"mkl|iomp|libomp|tbb|vcomp", s, re.I) for s in dlls),
            "Unexpected runtime dependency, or dumpbin could not parse the PE")
    require(all(v["map_entries"] or v["loaded_objects"] for v in evidence.values()),
            "Could not establish object inclusion from all three static archives")
    report["exe_sha256"] = hashlib.sha256(exe.read_bytes()).hexdigest()
    return exe


def run_and_check(exe, work):
    # Only the EXE and system DLL search paths are available in this process.
    work.mkdir()
    clean = {k: env[k] for k in ("SystemRoot", "WINDIR", "TEMP", "TMP", "COMSPEC") if k in env}
    clean["PATH"] = str(Path(env["SystemRoot"]) / "System32") + ";" + env["SystemRoot"]
    isolated = shutil.copy2(exe, work)
    text = capture([isolated], cwd=work, env=clean)
    print(text)
    for line in text.splitlines():
        key, _, tail = line.partition(" ")
        if key in {"MKL", "MSC", "THREADS"}:
            report[key] = tail.strip()
        if key == "GRID":
            grid, kind = tail.split()
            case = report["grids"][grid] = {"kind": kind, "errors": {}}
        if key == "METRIC":
            name, rel, mx, peak = tail.split()
            case["errors"][name] = dict(relative_l2=float(rel), max_abs=float(mx),
                                         max_abs_over_ref_peak=float(peak))
    require(report.get("THREADS") == "1", "Unexpected math library thread count")
    require(list(report["grids"]) == GRIDS, "Missing grids")
    for grid, case in report["grids"].items():
        w, h = map(int, grid.split("x"))
        data = (work / (grid + ".bin")).read_bytes()
        require(len(data) == 4*w*h*8, f"Incomplete output {grid}")
        case["sha256"] = hashlib.sha256(data).hexdigest()
        (OUT / (grid + ".bin")).write_bytes(data)
        require(set(case["errors"]) == {"forward", "backward", "roundtrip"}, "Incomplete test")
        for name, v in case["errors"].items():
            require(all(math.isfinite(x) and x >= 0 for x in v.values()) and
                    max(v["relative_l2"], v["max_abs_over_ref_peak"]) <= LIMIT,
                    f"Error exceeds threshold: {grid} {name}")
    report["passed"] = True


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    try:
        msvc_environment()
        report["toolset"] = env["VCToolsVersion"]
        report["sdk"] = env["WindowsSDKVersion"].rstrip("\\")
        with tempfile.TemporaryDirectory(dir=env["RUNNER_TEMP"]) as tmp:
            base = Path(tmp)
            exe = build(base, stage(base))
            run_and_check(exe, base / "isolated")
    finally:
        data = (json.dumps(report, indent=2, allow_nan=False) + "\n").encode()
        (OUT / "report.json").write_bytes(data)
        print("Report SHA256", hashlib.sha256(data).hexdigest())
