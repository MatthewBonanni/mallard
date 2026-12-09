#!/usr/bin/env bash
# Builds the wheel of the Python package, mallard-python, for one platform, for the release: tools/mallard with
# libmallard2d and libmallard3d (Serial, no MPI; HDF5 from the submodule, with its deflate filter, linked in), so
# that `pip install mallard-python` reads every output file without a build of Mallard:
#
#   wheel.sh SOURCE OUTDIR
#
#   OUTDIR/mallard_python-<version>-py3-none-<platform>.whl
#
# The wheel holds no extension module, so one wheel serves every Python 3.10+ of its platform. On Linux it is
# built in a manylinux_2_28 container (release.yml names it), whose auditwheel checks the libraries against the
# manylinux_2_28 policy and tags the wheel with it; on macOS against the system's zlib and libc++, for
# MACOSX_DEPLOYMENT_TARGET (default 14.0). PYTHON is a Python with build (and on Linux, auditwheel on PATH);
# JOBS the build's parallelism. Extra arguments go to Mallard's cmake.
set -euo pipefail

src=$(cd "$1" && pwd)
out=$(mkdir -p "$2" && cd "$2" && pwd)
shift 2
python=${PYTHON:-python3}
jobs=${JOBS:-3}
arch=$(uname -m)
case "$(uname -s)" in
    Linux) suffix=so platform=linux_$arch ;;
    Darwin)
        export MACOSX_DEPLOYMENT_TARGET=${MACOSX_DEPLOYMENT_TARGET:-14.0}
        suffix=dylib platform=macosx_${MACOSX_DEPLOYMENT_TARGET//./_}_$arch
        ;;
    *) echo "wheel.sh: $(uname -s): Linux or macOS" >&2; exit 2 ;;
esac

# Serial HDF5, static and position independent, so that the libraries carry it
hdf5="$out/hdf5"
cmake -S "$src/src/external/hdf5" -B "$out/build-hdf5" -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$hdf5" \
    -DBUILD_SHARED_LIBS=OFF -DBUILD_STATIC_LIBS=ON -DCMAKE_POSITION_INDEPENDENT_CODE=ON -DBUILD_TESTING=OFF \
    -DHDF5_ENABLE_ZLIB_SUPPORT=ON -DHDF5_BUILD_TOOLS=OFF -DHDF5_BUILD_EXAMPLES=OFF -DHDF5_BUILD_CPP_LIB=OFF \
    -DHDF5_BUILD_HL_LIB=OFF -DHDF5_BUILD_FORTRAN=OFF -DHDF5_BUILD_JAVA=OFF -DHDF5_BUILD_UTILS=OFF
cmake --build "$out/build-hdf5" --parallel "$jobs"
cmake --install "$out/build-hdf5"

stage="$out/package"
rm -rf "$stage" && mkdir -p "$stage/mallard/lib"
cp "$src/tools/pyproject.toml" "$stage/"
cp "$src"/tools/mallard/*.py "$stage/mallard/"
for dim in 2 3; do
    cmake -S "$src" -B "$out/build-$dim" -DCMAKE_BUILD_TYPE=Release -DMallard_DIM="$dim" -DUSE_SYSTEM_KOKKOS=OFF \
        -DMallard_ENABLE_TESTS=OFF -DMallard_ENABLE_MPI=OFF -DMallard_ENABLE_HDF5=ON -DHDF5_ROOT="$hdf5" \
        -DHDF5_USE_STATIC_LIBRARIES=ON -DMallard_ENABLE_ZLIB=ON -DMallard_INSTALL_COMPLETION=OFF "$@"
    cmake --build "$out/build-$dim" --parallel "$jobs" --target MallardLibrary
    cp "$out/build-$dim/src/libmallard${dim}d.$suffix" "$stage/mallard/lib/"
done
if [ "$suffix" = so ]; then strip --strip-unneeded "$stage"/mallard/lib/*; else strip -x "$stage"/mallard/lib/*; fi

rm -rf "$out/dist" && "$python" -m build --wheel --outdir "$out/dist" "$stage"
# setuptools tags a wheel without extension modules py3-none-any, pure: tag it with the platform of its
# libraries, which belong in platlib
"$python" - "$out/dist" "$platform" << 'EOF'
import base64, hashlib, pathlib, sys, zipfile

dist, platform = pathlib.Path(sys.argv[1]), sys.argv[2]
(pure,) = dist.glob("*-py3-none-any.whl")
files = {}
with zipfile.ZipFile(pure) as z:
    for name in z.namelist():
        files[name] = z.read(name)
(wheel,) = [n for n in files if n.endswith(".dist-info/WHEEL")]
text = files[wheel].decode().replace("Root-Is-Purelib: true", "Root-Is-Purelib: false")
files[wheel] = text.replace("Tag: py3-none-any", f"Tag: py3-none-{platform}").encode()
record = wheel[: -len("WHEEL")] + "RECORD"


def digest(data):
    return "sha256=" + base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()


files[record] = "".join(f"{n},{digest(d)},{len(d)}\n" for n, d in files.items() if n != record).encode()
files[record] += f"{record},,\n".encode()
target = dist / pure.name.replace("-py3-none-any.whl", f"-py3-none-{platform}.whl")
with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as z:
    for name, data in files.items():
        z.writestr(name, data)
pure.unlink()
EOF

if [ "$suffix" = so ]; then
    auditwheel repair --plat "manylinux_2_28_$arch" --wheel-dir "$out" "$out"/dist/*.whl
else
    otool -L "$stage"/mallard/lib/* |
        awk '!/:$/ && $1 !~ /^(\/usr\/lib|\/System|@rpath\/libmallard)/ { print; bad = 1 } END { exit bad }' ||
        { echo "wheel.sh: the libraries need libraries macOS does not provide" >&2; exit 1; }
    mv "$out"/dist/*.whl "$out/"
fi
ls "$out"/*.whl
