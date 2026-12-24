"""Build the pinned upstream vcxproj in a fresh Windows workspace, without edits."""
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import struct
import subprocess
import tempfile
import time
import urllib.request
import xml.etree.ElementTree as ET
import zipfile

import check_mkl
import cuda126
from cuda126 import capture, require

COMMIT = "079ff30ac9b3c7414e34c1964b4295ca5ad7836c"
TREE = "0189f2f706a5ffebce95dd5e110494d1dff12907"
SNAPSHOT = "665f30efa82e851cfffd541501a5e9dca0e16497a4e1ccc6197ab510bda663ac"
URL = "https://codeload.github.com/ju-bar/JMultiSliceLib/zip/" + COMMIT
PROJECT = "JMultiSliceLib.vcxproj"
HERE = Path(__file__).resolve().parent
OUT = Path.cwd() / "core-evidence"
REPORT = dict(upstream_commit=COMMIT, upstream_tree=TREE, upstream_url=URL,
              ci_commit=os.environ["GITHUB_SHA"], run_id=os.environ["GITHUB_RUN_ID"],
              attempt=os.environ["GITHUB_RUN_ATTEMPT"], image=os.environ.get("ImageVersion"),
              os=platform.platform(), configuration="Release|x64", build_ok=False,
              cuda_packages={}, mkl_packages={})


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def digest(files):
    return hashlib.sha256(json.dumps(files, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def checkout(base):
    archive = base / "upstream.zip"
    for i in range(3):
        try:
            with urllib.request.urlopen(URL, timeout=90) as response, archive.open("wb") as dst:
                shutil.copyfileobj(response, dst)
            break
        except OSError:
            if i == 2:
                raise
            time.sleep(3)
    with zipfile.ZipFile(archive) as z:
        require(z.comment.decode() == COMMIT, "GitHub archive commit mismatch")
        z.extractall(base)
    root = base / ("JMultiSliceLib-" + COMMIT)
    files = {p.relative_to(root).as_posix(): sha(p) for p in root.rglob("*") if p.is_file()}
    require(len(files) == 124 and digest(files) == SNAPSHOT, "Source snapshot mismatch")
    REPORT.update(input_files=len(files), snapshot_before=digest(files), project_sha256=files[PROJECT])
    print("Verified upstream", COMMIT, len(files), "original files", digest(files))
    return root, files


def verify_inputs(root, files):
    after = {k: sha(root / k) if (root / k).is_file() else None for k in files}
    changes = [k for k in files if files[k] != after[k]]
    REPORT.update(snapshot_after=digest(after), changed_inputs=changes)
    print("Changed original files:", changes)
    require(not changes, "Upstream inputs changed")


def inspect_library(path, project):
    info = {"filename": path.name, "bytes": path.stat().st_size, "sha256": sha(path)}
    REPORT["library"] = info
    print("Output", info)
    # First COFF archive linker member maps public names to object offsets.
    with path.open("rb") as f:
        require(f.read(8) == b"!<arch>\n", "Not a library archive")
        header = f.read(60)
        require(header[:16].strip() == b"/", "First linker member missing")
        size = int(header[48:58])
        count = struct.unpack(">I", f.read(4))[0]
        require(4+4*count < size < info["bytes"], "Invalid archive index")
        f.seek(4*count, os.SEEK_CUR)
        names = set(f.read(size-4-4*count).split(b"\0"))
    wanted = ["GetJMSVersion", "InitCore", "CPUMultislice", "GPUMultislice", "Cleanup"]
    info["public_symbols"] = {s: s.encode() in names for s in wanted}
    print("Public entry points:", info["public_symbols"])
    listing = capture(["lib.exe", "/NOLOGO", "/LIST", path])
    members = [Path(x.strip()).name for x in listing.splitlines() if x.strip()]
    project_xml = ET.parse(project)
    sources = [Path(x.attrib["Include"]).name for x in project_xml.iter()
               if x.tag.split("}")[-1] in ("ClCompile","CudaCompile") and "Include" in x.attrib]
    lower = {m.lower() for m in members}
    objects = {s: next((m for m in (s+".obj", Path(s).stem+".obj") if m.lower() in lower), None)
               for s in sources}
    info.update(index_entries=count, member_count=len(members), source_objects=objects)
    print("Source objects:", objects)
    require(all(info["public_symbols"].values()), "Missing public symbols")
    require(len(objects) == 20 and all(objects.values()), "Check archive members against project")


def build(vs, cuda, root):
    project = root / PROJECT
    exe = vs / "MSBuild/Current/Bin/amd64/MSBuild.exe"
    opts = [PROJECT, "/nologo", "/t:Build", "/m:1", "/nr:false", "/v:normal",
            "/p:Configuration=Release", "/p:Platform=x64", "/p:PreferredToolArchitecture=x64",
            f"/p:CudaToolkitCustomDir={cuda}"]
    REPORT.update(msbuild=capture([exe, "/nologo", "/version"]), command=[str(exe), *opts],
                  toolset=os.environ["VCToolsVersion"], sdk=os.environ["WindowsSDKVersion"],
                  nvcc=capture(["nvcc", "--version"]).splitlines()[-2:])
    print("Build command:", subprocess.list2cmdline([str(exe), *opts]))
    log = OUT / "msbuild.log"
    with cuda126.build_customizations(vs, cuda), log.open("wb") as output:
        started = time.monotonic()
        result = subprocess.run([exe, *opts], cwd=root, stdout=output, stderr=subprocess.STDOUT,
                                timeout=720)
        REPORT["msbuild_seconds"] = round(time.monotonic()-started, 3)
    text = log.read_text(encoding="utf-8-sig", errors="replace")
    lines = text.splitlines()
    errors = [x.strip() for x in lines if re.search(r"\b(?:fatal )?error\b\s*[\w-]*\s*:", x, re.I)]
    warnings = list(dict.fromkeys(x.strip() for x in lines if re.search(r"\bwarning\b\s*[\w-]*\s*:", x, re.I)))
    nvcc = [x.strip() for x in lines if "nvcc.exe" in x.lower() and "gencode" in x]
    arch = sorted(set(re.findall(r"\bsm_\d+", " ".join(nvcc))))
    REPORT.update(returncode=result.returncode, architectures=arch, warnings=warnings,
                  first_error=errors[0] if errors else None,
                  msvc_fp_fast="/fp:fast" in text.lower(),
                  unsupported_override="allow-unsupported-compiler" in text or
                                       "_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH" in text)
    print("MSBuild seconds", REPORT["msbuild_seconds"], "GPU targets", arch)
    print("Original /fp:fast used:", REPORT["msvc_fp_fast"], "warning lines:", len(warnings))
    for line in warnings[:8]:
        print(line[:500])
    if result.returncode:
        print("First error:", REPORT["first_error"])
        print("\n".join(lines[-20:])[-4500:])
        raise RuntimeError(f"MSBuild returned {result.returncode}")
    lib = root / "x64/Release/JMultiSliceLib.lib"
    require(lib.is_file() and lib.stat().st_size > 0, "Missing Release library")
    REPORT["build_ok"] = True
    return lib


def package(base, root, library):
    # Do not expose the combined static archive in a public Actions download.
    # To retrieve a future build, replace the public certificate with your own.
    # Private keys must stay off the runner and out of the repository.
    cert = HERE / "core/recipient.pem"
    if not cert.exists():
        print("No delivery certificate. Verification only.")
        return
    bundle = base / "JMultiSliceLib.zip"
    with zipfile.ZipFile(bundle, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        z.write(library, library.name)
        z.write(root / "LICENSE", "upstream/LICENSE")
        z.write(root / "ReadMe.txt", "upstream/ReadMe.txt")
        z.write(OUT / "msbuild.log", "msbuild.log")
        z.writestr("build.json", json.dumps(REPORT, indent=2))
        for p in (base / "notices").rglob("*"):
            if p.is_file() and p.suffix.lower() in (".txt", ".rtf", ".pdf", ".html", ".md"):
                z.write(p, "notices/" + p.relative_to(base / "notices").as_posix())
    openssl = shutil.which("openssl.exe") or str(Path(os.environ["ProgramFiles"]) / "Git/usr/bin/openssl.exe")
    sealed = base / "delivery.cms"
    subprocess.run([openssl, "cms", "-encrypt", "-binary", "-aes-256-cbc", "-in", bundle,
                    "-outform", "DER", "-out", sealed, cert], check=True, timeout=100)
    parts = Path.cwd() / "core-transfer"
    parts.mkdir(exist_ok=True)
    REPORT["package_sha256"] = sha(bundle)
    REPORT["parts"] = []
    with sealed.open("rb") as stream:
        while chunk := stream.read(40*1024**2):
            name = "part-%02d" % (1+len(REPORT["parts"]))
            (parts / name).write_bytes(chunk)
            REPORT["parts"].append(dict(name=name, bytes=len(chunk), sha256=hashlib.sha256(chunk).hexdigest()))
    print("Private transfer:", bundle.stat().st_size, "compressed bytes in", len(REPORT["parts"]), "parts")
    require(0 < len(REPORT["parts"]) <= 6, "Unexpected transfer size")


def main():
    require(os.environ.get("PROBE_RUNNER") == "github-hosted", "Only run on hosted VMs")
    with tempfile.TemporaryDirectory(dir=os.environ["RUNNER_TEMP"]) as tmp:
        base = Path(tmp)
        root, before = checkout(base)
        vs = cuda126.msvc_environment()
        cuda = cuda126.stage(base, REPORT["cuda_packages"])
        check_mkl.stage(base)
        REPORT["mkl_packages"] = check_mkl.report["packages"]
        try:
            library = build(vs, cuda, root)
        finally:
            verify_inputs(root, before)
        try:
            inspect_library(library, root / PROJECT)
            REPORT["archive_checked"] = True
        finally:
            package(base, root, library)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    try:
        main()
    finally:
        summary = (json.dumps(REPORT, indent=2) + "\n").encode()
        (OUT / "build.json").write_bytes(summary)
        print("Build report SHA256", hashlib.sha256(summary).hexdigest())
