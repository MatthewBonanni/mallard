#!/usr/bin/env bash
# Builds the wheel of the Python package, mallard-python, for one platform, for the release: tools/mallard, the
# solvers mallard2d and mallard3d with the commands mallard, mallard2d and mallard3d that run them, the reader
# libraries libmallard2d and libmallard3d, and the examples, mechanisms and templates (share/mallard), so that
# `pip install mallard-python` runs cases and reads their output without a build of Mallard:
#
#   wheel.sh SOURCE OUTDIR
#
#   OUTDIR/mallard_python-<version>-py3-none-<platform>.whl
#
# The solvers run on one node: CPU, without MPI, with OpenMP on Linux and Kokkos' Threads on macOS (Apple Clang
# has no OpenMP); Kokkos, HDF5 (with its deflate filter) and CGNS are linked in, the pinned releases of
# cmake/dependencies.cmake. On x86-64 the wheel carries the solvers twice, built for x86-64 and for x86-64-v3
# (AVX2, FMA), and the commands run the second where the CPU has its features (tools/_mallard_launcher.py).
# The wheel holds no extension module, so one wheel serves every Python 3.10+ of its platform. On Linux it is
# built in a manylinux_2_28 container (release.yml names it), whose auditwheel checks the binaries against the
# manylinux_2_28 policy, carries the OpenMP runtime and tags the wheel; on macOS against the system's zlib and
# libc++, for MACOSX_DEPLOYMENT_TARGET (default 14.0). PYTHON is a Python with build (and on Linux, auditwheel on
# PATH); JOBS the build's parallelism. Extra arguments go to Mallard's cmake.
set -euo pipefail

src=$(cd "$1" && pwd)
out=$(mkdir -p "$2" && cd "$2" && pwd)
shift 2
python=${PYTHON:-python3}
jobs=${JOBS:-3}
arch=$(uname -m)
case "$(uname -s)" in
    Linux) suffix=so platform=linux_$arch backend=(-DKokkos_ENABLE_OPENMP=ON) ;;
    Darwin)
        export MACOSX_DEPLOYMENT_TARGET=${MACOSX_DEPLOYMENT_TARGET:-14.0}
        suffix=dylib platform=macosx_${MACOSX_DEPLOYMENT_TARGET//./_}_$arch backend=(-DKokkos_ENABLE_THREADS=ON)
        ;;
    *) echo "wheel.sh: $(uname -s): Linux or macOS" >&2; exit 2 ;;
esac
# The CPU targets of the solvers: the first builds the reader libraries and share/mallard too
targets=(baseline)
[ "$platform" = linux_x86_64 ] && targets+=(x86-64-v3)

# The pinned sources of the libraries Mallard links (cmake/dependencies.cmake), downloaded once for every
# build, or taken from SOURCE/external (a release source archive) to build offline. Naming each source tree
# and never looking for installed packages keeps the system's libraries out of the wheel
deps=(-DFETCHCONTENT_TRY_FIND_PACKAGE_MODE=NEVER)
for name in kokkos hdf5 cgns toml11 yaml-cpp; do
    dir="$src/external/$name"
    if [ ! -f "$dir/CMakeLists.txt" ]; then
        dir="$out/external/$name"
        [ -f "$dir/CMakeLists.txt" ] || cmake -DDESTINATION="$out/external" -DNAMES="$name" -P "$src/cmake/dependencies.cmake"
    fi
    deps+=("-DFETCHCONTENT_SOURCE_DIR_$(tr a-z A-Z <<< "$name")=$dir")
done

stage="$out/package"
solver="$stage/mallard/_solver"
rm -rf "$stage" && mkdir -p "$solver"
cp "$src/tools/pyproject.toml" "$src/tools/_mallard_launcher.py" "$stage/"
cp "$src"/tools/mallard/*.py "$stage/mallard/"
cat >> "$stage/pyproject.toml" << 'EOF'

# The solvers of a wheel (docker/wheel.sh)
[project.scripts]
mallard = "_mallard_launcher:mallard"
mallard2d = "_mallard_launcher:mallard2d"
mallard3d = "_mallard_launcher:mallard3d"
EOF
for target in "${targets[@]}"; do
    flags=()
    bin="$solver/bin"
    if [ "$target" != baseline ]; then
        flags=(-DCMAKE_C_FLAGS="-march=$target" -DCMAKE_CXX_FLAGS="-march=$target")
        bin="$solver/bin-$target"
    fi
    mkdir -p "$bin"
    for dim in 2 3; do
        build="$out/build-$target-$dim"
        cmake -S "$src" -B "$build" -DCMAKE_BUILD_TYPE=Release -DMallard_DIM="$dim" "${deps[@]}" "${backend[@]}" \
            ${flags[@]+"${flags[@]}"} -DMallard_ENABLE_TESTS=OFF -DMallard_ENABLE_MPI=OFF -DMallard_ENABLE_HDF5=ON \
            -DMallard_ENABLE_CGNS=ON -DMallard_ENABLE_ZLIB=ON -DMallard_INSTALL_COMPLETION=OFF "$@"
        if [ "$target" = baseline ]; then
            # Installed, for share/mallard as cmake --install lays it out: the solvers find it in bin/../share
            cmake --build "$build" --parallel "$jobs"
            rm -rf "$out/install" && cmake --install "$build" --prefix "$out/install" > /dev/null
            cp "$build/src/libmallard${dim}d.$suffix" "$stage/mallard/"
            rm -rf "$solver/share" && mkdir -p "$solver/share" && cp -R "$out/install/share/mallard" "$solver/share/"
        else
            cmake --build "$build" --parallel "$jobs" --target mallard
        fi
        cp "$build/src/mallard${dim}d" "$bin/"
    done
done
if [ "$suffix" = so ]; then
    strip --strip-unneeded "$stage"/mallard/*.so "$solver"/bin*/*
else
    strip -x "$stage"/mallard/*.dylib && strip "$solver"/bin*/*
fi

rm -rf "$out/dist" && "$python" -m build --wheel --outdir "$out/dist" "$stage"
# setuptools tags a wheel without extension modules py3-none-any, pure: tag it with the platform of its
# binaries, which belong in platlib. Zip entries lose their permissions unless given: the solvers stay executable
"$python" - "$out/dist" "$platform" << 'EOF'
import base64, hashlib, pathlib, sys, zipfile

dist, platform = pathlib.Path(sys.argv[1]), sys.argv[2]
(pure,) = dist.glob("*-py3-none-any.whl")
files, modes = {}, {}
with zipfile.ZipFile(pure) as z:
    for info in z.infolist():
        files[info.filename] = z.read(info)
        modes[info.filename] = info.external_attr
(wheel,) = [n for n in files if n.endswith(".dist-info/WHEEL")]
text = files[wheel].decode().replace("Root-Is-Purelib: true", "Root-Is-Purelib: false")
files[wheel] = text.replace("Tag: py3-none-any", f"Tag: py3-none-{platform}").encode()
record = wheel[: -len("WHEEL")] + "RECORD"


def digest(data):
    return "sha256=" + base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()


files[record] = "".join(f"{n},{digest(d)},{len(d)}\n" for n, d in files.items() if n != record).encode()
files[record] += f"{record},,\n".encode()
target = dist / pure.name.replace("-py3-none-any.whl", f"-py3-none-{platform}.whl")
with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
    for name, data in files.items():
        info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
        info.compress_type = zipfile.ZIP_DEFLATED
        info.external_attr = modes.get(name, 0o644 << 16)
        z.writestr(info, data)
pure.unlink()
EOF

if [ "$suffix" = so ]; then
    auditwheel repair --plat "manylinux_2_28_$arch" --wheel-dir "$out" "$out"/dist/*.whl
else
    otool -L "$stage"/mallard/*.dylib "$solver"/bin/* |
        awk '!/:$/ && $1 !~ /^(\/usr\/lib|\/System|@rpath\/libmallard)/ { print; bad = 1 } END { exit bad }' ||
        { echo "wheel.sh: the binaries need libraries macOS does not provide" >&2; exit 1; }
    mv "$out"/dist/*.whl "$out/"
fi
ls -l "$out"/*.whl
