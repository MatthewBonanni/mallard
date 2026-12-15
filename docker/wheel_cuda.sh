#!/usr/bin/env bash
# Builds the wheel of Mallard's solvers for NVIDIA GPUs, mallard-solver-cuda13, for one Linux architecture, for
# the release: the portable binaries' CUDA build (docker/archive.sh cuda13 mpich), mallard2d and mallard3d with
# every library they need but the driver's, in the package mallard_cuda, which the commands of mallard-solver
# run in place of its CPU solvers where an NVIDIA GPU can (tools/solver/mallard_solver). The extra
# mallard-solver[cuda] installs it: `uv tool install "mallard-solver[cuda]"`.
#
#   wheel_cuda.sh SOURCE OUTDIR [CMAKE_ARGS...]
#
#   OUTDIR/mallard_solver_cuda13-<version>-py3-none-manylinux_2_28_<arch>.whl
#
# Run it in a manylinux_2_28 container with GCC, mpich-devel, zlib-devel and the CUDA 13 toolkit's nvcc,
# cudart and cuobjdump on PATH (release.yml installs them). PTX of compute_80 alone, no machine code, which keeps
# the wheel under PyPI's 100 MB per file: the driver compiles it for the GPU, from the A100 on, at the first run
# and caches it (~/.nv/ComputeCache). The CUDA runtime comes with the solvers (nvcc links it in; archive.sh would copy a
# shared one into lib/), so the wheel needs only the driver (R580 or newer), not NVIDIA's runtime wheels.
# PYTHON is a Python with build; JOBS the build's parallelism.
set -euo pipefail

src=$(cd "$1" && pwd)
out=$(mkdir -p "$2" && cd "$2" && pwd)
shift 2
python=${PYTHON:-python3}
arch=$(uname -m)

CUDA_PTX_ONLY=1 JOBS=${JOBS:-3} "$src/docker/archive.sh" "$src" "$out/archive" cuda13 mpich "$@"
tree=$(echo "$out"/archive/stage/mallard-*-cuda13-mpich)
[ -d "$tree" ] || { echo "wheel_cuda.sh: no archive tree in $out/archive/stage" >&2; exit 1; }

glibc=$(sed -n 's/^glibc = "\(.*\)"/\1/p' "$tree/share/mallard/archive.toml")
[ "$(printf '%s\n2.28\n' "$glibc" | sort -t. -k1,1n -k2,2n | tail -n 1)" = 2.28 ] ||
    { echo "wheel_cuda.sh: the solvers need glibc $glibc, newer than manylinux_2_28's" >&2; exit 1; }
for exe in mallard2d mallard3d; do
    elves=$(cuobjdump --list-elf "$tree/bin/$exe" 2>&1 | grep -c '^ELF file' || true)
    ptx=$(cuobjdump --list-ptx "$tree/bin/$exe" 2>&1 | grep -c '^PTX file' || true)
    echo "$exe: $ptx PTX, $elves machine code"
    [ "$ptx" -gt 0 ] && [ "$elves" = 0 ] ||
        { cuobjdump --list-elf "$tree/bin/$exe" >&2; echo "wheel_cuda.sh: $exe is not PTX alone" >&2; exit 1; }
    ! readelf -d "$tree/bin/$exe" | grep -q 'libcuda\.so' || { echo "wheel_cuda.sh: $exe needs libcuda.so at start" >&2; exit 1; }
done

version=$(sed -n 's/^__version__ = "\(.*\)"/\1/p' "$src/tools/mallard/_version.py")
stage="$out/package"
rm -rf "$stage" && mkdir -p "$stage/mallard_cuda/bin"
cp "$tree/bin/mallard2d" "$tree/bin/mallard3d" "$stage/mallard_cuda/bin/"
cp -R "$tree/lib" "$stage/mallard_cuda/lib"
cat > "$stage/mallard_cuda/__init__.py" << 'EOF'
"""Mallard's solvers for NVIDIA GPUs (CUDA 13: PTX for every GPU from the A100 on; driver R580 or newer).

The commands of mallard-solver run them in place of its CPU solvers: uv tool install "mallard-solver[cuda]".
"""
import os

BIN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "bin")
EOF
cat > "$stage/pyproject.toml" << EOF
[build-system]
requires = ["setuptools>=64"]
build-backend = "setuptools.build_meta"

[project]
name = "mallard-solver-cuda13"
version = "$version"
description = "Mallard's solvers for NVIDIA GPUs (CUDA 13), run by the commands of mallard-solver"
readme = { content-type = "text/markdown", text = """
The CUDA build of [Mallard](https://github.com/MatthewBonanni/mallard)'s solvers, mallard2d and mallard3d, for
NVIDIA GPUs from the A100 on, with a driver of R580 or newer. They carry PTX for every GPU from the A100 on,
which the driver compiles at the first run and caches in ~/.nv/ComputeCache (raise CUDA_CACHE_MAXSIZE if
needed). Install it through mallard-solver, whose \`mallard\` command then runs it on the GPU:

\`\`\`sh
uv tool install "mallard-solver[cuda]"      # or, in a uv environment: uv pip install "mallard-solver[cuda]"
mallard new sod && cd sod && mallard -i input.toml
\`\`\`

Guide: [Installation](https://github.com/MatthewBonanni/mallard/blob/main/docs/installation.md).
""" }
license = "Apache-2.0"
requires-python = ">=3.10"
dependencies = ["mallard-solver==$version"]

[project.urls]
Homepage = "https://github.com/MatthewBonanni/mallard"
Documentation = "https://github.com/MatthewBonanni/mallard/blob/main/docs/installation.md"

[tool.setuptools]
packages = ["mallard_cuda", "mallard_cuda.bin", "mallard_cuda.lib"]

[tool.setuptools.package-data]
"mallard_cuda.bin" = ["*"]
"mallard_cuda.lib" = ["*"]
EOF

rm -rf "$out/dist" && "$python" -m build --wheel --outdir "$out/dist" "$stage"
# setuptools tags a wheel without extension modules py3-none-any: tag it manylinux_2_28, which archive.sh's
# check of every file's symbols and libraries (the system's C and C++ runtimes and the driver only) stands for,
# keeping each file's mode, which pip and uv give the installed files
"$python" - "$out/dist" "manylinux_2_28_$arch" << 'EOF'
import base64, hashlib, pathlib, sys, zipfile

dist, platform = pathlib.Path(sys.argv[1]), sys.argv[2]
(pure,) = dist.glob("*-py3-none-any.whl")
with zipfile.ZipFile(pure) as z:
    files = [(info, z.read(info)) for info in z.infolist()]
names = [info.filename for info, _ in files]
(wheel,) = [n for n in names if n.endswith(".dist-info/WHEEL")]
record = wheel[: -len("WHEEL")] + "RECORD"


def digest(data):
    return "sha256=" + base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()


for i, (info, data) in enumerate(files):
    if info.filename == wheel:
        text = data.decode().replace("Root-Is-Purelib: true", "Root-Is-Purelib: false")
        files[i] = (info, text.replace("Tag: py3-none-any", f"Tag: py3-none-{platform}").encode())
lines = "".join(f"{i.filename},{digest(d)},{len(d)}\n" for i, d in files if i.filename != record)
files = [(i, (lines + f"{record},,\n").encode() if i.filename == record else d) for i, d in files]
target = dist.parent / pure.name.replace("-py3-none-any.whl", f"-py3-none-{platform}.whl")
with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
    for info, data in files:
        info.compress_type = zipfile.ZIP_DEFLATED
        z.writestr(info, data, compresslevel=9)
EOF
wheel=$(echo "$out"/mallard_solver_cuda13-*-manylinux_2_28_"$arch".whl)
"$python" -m zipfile -l "$wheel"
echo "wheel_cuda.sh: $wheel ($(stat -c %s "$wheel") bytes)"
