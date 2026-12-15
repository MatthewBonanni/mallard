#!/usr/bin/env bash
# Builds the wheels of the release for one platform, from one build of Mallard (2D and 3D):
#
#   wheel.sh SOURCE OUTDIR
#
#   OUTDIR/mallard_python-<version>-py3-none-<platform>.whl   the Python package, tools/mallard, with the
#       reader libraries libmallard2d and libmallard3d: `uv pip install mallard-python` reads every output file
#   OUTDIR/mallard_solver-<version>-py3-none-<platform>.whl   the solvers mallard2d and mallard3d, the commands
#       mallard, mallard2d and mallard3d that run them (tools/solver), and share/mallard (examples, mechanisms,
#       templates); it depends on mallard-python of its version: `uv pip install mallard-solver` runs cases
#
# The solvers run on one node: CPU, without MPI, with OpenMP on Linux and Kokkos' Threads on macOS (Apple Clang
# has no OpenMP). Kokkos, HDF5 (with its deflate filter) and CGNS, the pinned releases of
# cmake/dependencies.cmake, are linked in. On x86-64 the solvers are built twice, for x86-64 and x86-64-v3 (AVX2,
# FMA), and the commands run the second where the CPU has its features.
# Neither wheel holds an extension module, so each serves every Python 3.10+ of its platform. On Linux they are
# built in a manylinux_2_28 container (release.yml names it), whose auditwheel checks the binaries against the
# manylinux_2_28 policy, carries the OpenMP runtime and tags the wheels; on macOS against the system's zlib and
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
# build, or taken from SOURCE/external (a release source archive) to build offline. Installed packages are never
# used, but for the HDF5 built here, which keeps the system's libraries out of the wheel
deps=(-DCMAKE_IGNORE_PREFIX_PATH="/opt/homebrew;/usr/local")
for name in kokkos hdf5 cgns toml11 yaml-cpp; do
    dir="$src/external/$name"
    if [ ! -f "$dir/CMakeLists.txt" ]; then
        dir="$out/external/$name"
        [ -f "$dir/CMakeLists.txt" ] || cmake -DDESTINATION="$out/external" -DNAMES="$name" -P "$src/cmake/dependencies.cmake"
    fi
    [ "$name" = hdf5 ] && { hdf5_src=$dir; continue; }
    deps+=("-DFETCHCONTENT_SOURCE_DIR_$(tr a-z A-Z <<< "$name")=$dir" "-DCMAKE_DISABLE_FIND_PACKAGE_$name=ON")
done
# HDF5, static (position independent, for the reader libraries) with its deflate filter, installed on its own
# first: CGNS, built with Mallard, finds it there, as Mallard does
hdf5="$out/hdf5"
cmake -S "$hdf5_src" -B "$out/build-hdf5" -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$hdf5" \
    -DCMAKE_IGNORE_PREFIX_PATH="/opt/homebrew;/usr/local" -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
    -DBUILD_SHARED_LIBS=OFF -DBUILD_STATIC_LIBS=ON -DBUILD_TESTING=OFF -DHDF5_ENABLE_ZLIB_SUPPORT=ON \
    -DHDF5_BUILD_TOOLS=OFF -DHDF5_BUILD_EXAMPLES=OFF -DHDF5_BUILD_HL_LIB=OFF -DHDF5_BUILD_CPP_LIB=OFF \
    -DHDF5_BUILD_FORTRAN=OFF -DHDF5_BUILD_JAVA=OFF -DHDF5_BUILD_UTILS=OFF -DHDF5_BUILD_DOC=OFF > /dev/null
cmake --build "$out/build-hdf5" --parallel "$jobs" > /dev/null
cmake --install "$out/build-hdf5" > /dev/null
deps+=(-DHDF5_ROOT="$hdf5" -DHDF5_USE_STATIC_LIBRARIES=ON)

python_stage="$out/python"
solver_stage="$out/solver"
solver="$solver_stage/mallard_solver"
rm -rf "$python_stage" "$solver_stage" && mkdir -p "$python_stage/mallard" "$solver"
cp "$src/tools/pyproject.toml" "$python_stage/"
cp "$src"/tools/mallard/*.py "$python_stage/mallard/"
cp "$src/tools/solver/pyproject.toml" "$solver_stage/"
cp "$src"/tools/solver/mallard_solver/*.py "$src/tools/mallard/_version.py" "$solver/"
version=$(sed -n 's/^__version__ = "\(.*\)"$/\1/p' "$src/tools/mallard/_version.py")
echo "mallard-python==$version" > "$solver_stage/requirements.txt"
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
            cp "$build/src/libmallard${dim}d.$suffix" "$python_stage/mallard/"
            rm -rf "$solver/share" && mkdir -p "$solver/share" && cp -R "$out/install/share/mallard" "$solver/share/"
        else
            cmake --build "$build" --parallel "$jobs" --target mallard
        fi
        cp "$build/src/mallard${dim}d" "$bin/"
    done
    # In place of the symlink of an install, which a wheel cannot hold: the commands that run the front end
    # from the solvers' directory (mallard install verify, mallard new) find it there
    cat > "$bin/mallard" << 'EOF'
#!/bin/bash
# Run as mallard, a solver is the front end that runs the solver of the case's dimension (src/front_end.h)
exec -a mallard "${BASH_SOURCE[0]%/*}/mallard2d" "$@"
EOF
    chmod 755 "$bin/mallard"
done
if [ "$suffix" = so ]; then
    strip --strip-unneeded "$python_stage"/mallard/*.so "$solver"/bin*/mallard?d
else
    strip -x "$python_stage"/mallard/*.dylib && strip "$solver"/bin*/mallard?d
fi

# setuptools tags a wheel without extension modules py3-none-any, pure: tag it with the platform of its
# binaries, which belong in platlib. Each entry keeps its permissions: the solvers stay executable
retag() {
    "$python" - "$1" "$platform" << 'EOF'
import base64, hashlib, pathlib, sys, zipfile

pure, platform = pathlib.Path(sys.argv[1]), sys.argv[2]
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
target = pure.with_name(pure.name.replace("-py3-none-any.whl", f"-py3-none-{platform}.whl"))
with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
    for name, data in files.items():
        info = zipfile.ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
        info.compress_type = zipfile.ZIP_DEFLATED
        info.external_attr = modes[name] or 0o644 << 16
        z.writestr(info, data)
pure.unlink()
EOF
}

rm -rf "$out/dist" "$out"/*.whl && mkdir "$out/dist"
for stage in "$python_stage" "$solver_stage"; do
    "$python" -m build --wheel --outdir "$out/dist" "$stage"
done
for pure in "$out"/dist/*-py3-none-any.whl; do retag "$pure"; done

if [ "$suffix" = so ]; then
    for wheel in "$out"/dist/*.whl; do
        auditwheel repair --plat "manylinux_2_28_$arch" --wheel-dir "$out" "$wheel"
    done
else
    otool -L "$python_stage"/mallard/*.dylib "$solver"/bin*/mallard?d |
        awk '!/:$/ && $1 !~ /^(\/usr\/lib|\/System|@rpath\/libmallard)/ { print; bad = 1 } END { exit bad }' ||
        { echo "wheel.sh: the binaries need libraries macOS does not provide" >&2; exit 1; }
    mv "$out"/dist/*.whl "$out/"
fi
ls -l "$out"/*.whl
