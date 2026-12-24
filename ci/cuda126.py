"""Stage a pinned, compile-only CUDA 12.6.3 toolkit on a disposable Windows runner."""
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import time
import urllib.error
import urllib.request
import zipfile
from contextlib import contextmanager, ExitStack

LOCK = json.loads(Path(__file__).with_suffix(".lock.json").read_text(encoding="utf-8"))


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def capture(args, **kwargs):
    proc = subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          timeout=150, **kwargs)
    out = proc.stdout.decode("utf-8-sig", "replace").strip()
    if proc.returncode:
        print(out[-6500:])
        raise subprocess.CalledProcessError(proc.returncode, args)
    return out


def msvc_environment():
    finder = Path(os.environ["ProgramFiles(x86)"]) / "Microsoft Visual Studio/Installer/vswhere.exe"
    found = capture([finder, "-latest", "-products", "*", "-version", "[17.0,18.0)",
                     "-requires", "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                     "-property", "installationPath", "-utf8"])
    require(found, "VS 2022 with x64 C++ tools not found")
    vs = Path(found)
    bat = vs / "VC/Auxiliary/Build/vcvars64.bat"
    # Keep the compiler environment in this process only. Never log the environment.
    cmd = f'cmd.exe /d /u /c call "{bat}" >nul && set'
    proc = subprocess.run(cmd, check=True, stdout=subprocess.PIPE, timeout=60)
    for line in proc.stdout.decode("utf-16le").splitlines():
        key, sep, value = line.partition("=")
        if sep and key:
            os.environ[key] = value
    require(os.environ.get("VSCMD_ARG_TGT_ARCH") == "x64", "vcvars64 initialization failed")
    return vs


def download(name, entry, directory):
    path = directory / entry["url"].rsplit("/", 1)[1]
    for attempt in range(3):
        try:
            with urllib.request.urlopen(entry["url"], timeout=70) as resp, path.open("wb") as dst:
                shutil.copyfileobj(resp, dst, length=1024 * 1024)
            break
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)
    require(path.stat().st_size == entry["bytes"], f"{name}: size mismatch")
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    require(digest == entry["sha256"], f"{name}: SHA-256 mismatch")
    print(f"Verified {name}  {path.stat().st_size} bytes  {digest}")
    return path


def unpack_cufft(pkg, root):
    # Read the package payload, not the solver metadata. Never install the runtime.
    with zipfile.ZipFile(pkg) as z:
        member, = [x for x in z.namelist() if x.startswith("pkg-") and x.endswith(".tar.zst")]
        zst = pkg.parent / "cufft.tar.zst"
        zst.write_bytes(z.read(member))
    raw = subprocess.check_output(["7z.exe", "x", "-so", "-bd", str(zst)], timeout=30)
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:") as tar:
        members = {m.name.removeprefix("./"): m for m in tar if m.isfile()}
        for key, expected in LOCK["cufft_files"].items():
            data = tar.extractfile(members[key]).read()
            require(hashlib.sha256(data).hexdigest() == expected, f"{key}: invalid hash")
            dest = root / ("include" if key.endswith(".h") else "lib/x64") / Path(key).name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)


def stage(directory, verified):
    cuda = directory / "cuda"
    for name, entry in LOCK["packages"].items():
        archive = download(name, entry, directory)
        verified[name] = entry["sha256"]
        if name == "libcufft-dev":
            unpack_cufft(archive, cuda)
            continue
        # Merge only the toolkit trees. Keep package notices outside the build output.
        with zipfile.ZipFile(archive) as z:
            z.extractall(directory)
        dist = directory / archive.stem
        require(dist.is_dir(), f"missing extracted folder {dist.name}")
        for child in dist.iterdir():
            if child.is_dir() and child.name in ("bin", "include", "lib", "nvvm", "visual_studio_integration"):
                shutil.copytree(child, cuda / child.name, dirs_exist_ok=True)
    for rel in ["bin/nvcc.exe", "include/cuda_runtime.h", "include/cuda/atomic",
                "nvvm/bin/cicc.exe", "nvvm/libdevice/libdevice.10.bc", "lib/x64/cudart_static.lib",
                "include/cufft.h", "lib/x64/cufft.lib", "include/cooperative_groups.h"]:
        require((cuda / rel).is_file(), f"missing {rel}")
    os.environ["CUDA_PATH"] = os.environ["CUDA_PATH_V12_6"] = str(cuda)
    os.environ["PATH"] = str(cuda / "bin") + os.pathsep + os.environ["PATH"]
    return cuda


@contextmanager
def build_customizations(vs, cuda):
    """Use the same two imports as the upstream .vcxproj. Leave existing files intact."""
    require(os.environ.get("PROBE_RUNNER") == "github-hosted", "Hosted runner only")
    src = cuda / "visual_studio_integration/MSBuildExtensions"
    dst = vs / "MSBuild/Microsoft/VC/v170/BuildCustomizations"
    require(dst.is_dir(), "VS 2022 BuildCustomizations path missing")
    for name in ["CUDA 12.6.props", "CUDA 12.6.targets", "Nvda.Build.CudaTasks.v12.6.dll"]:
        require((src / name).is_file(), f"extension missing: {name}")
    with ExitStack() as cleanup:
        for path in src.iterdir():
            if not path.is_file():
                continue
            dest = dst / path.name
            if dest.exists():
                require(path.read_bytes() == dest.read_bytes(), f"conflicting {dest.name}")
                continue
            with dest.open("xb") as f:
                cleanup.callback(dest.unlink, missing_ok=True)
                f.write(path.read_bytes())
        yield
