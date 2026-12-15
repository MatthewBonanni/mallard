#!/bin/sh
# Builds the heat_blob plugin against an installed Mallard (find_package(Mallard COMPONENTS plugin2d)), runs
# examples/plugin with it, and the same heat release as an expression source, and checks that both write the same
# values bit for bit (mallard diff). Then checks that mallard refuses a key the plugin does not read.
#
#   examples/plugin/ci.sh PREFIX WORKDIR
set -eu
prefix=$(cd "$1" && pwd)
mkdir -p "$2"
work=$(cd "$2" && pwd)
here=$(cd "$(dirname "$0")" && pwd)
cmake -S "$here" -B "$work/build" -DCMAKE_PREFIX_PATH="$prefix" -DCMAKE_BUILD_TYPE=Release
cmake --build "$work/build"
plugin=$(find "$work/build" -maxdepth 1 -name 'libheat_blob.*' | head -n 1)
test -n "$plugin" || { echo "the build wrote no libheat_blob"; exit 1; }
for run in plugin expression; do
    rm -rf "${work:?}/$run"
    mkdir -p "$work/$run"
done
sed "s|build/libheat_blob.so|$plugin|" "$here/input.toml" > "$work/plugin/input.toml"
# The plugin's release as an expression: the same operations in the same order
python3 - "$here/input.toml" "$work/expression/input.toml" <<'PY'
import re, sys
text = open(sys.argv[1]).read()
text = re.sub(r'^plugins = .*\n', '', text, flags=re.M)
text = re.sub(r'type = "heat_blob"\nrate = 20.0\nradius = 0.1\ncenter = \[0.5, 0.5\]\n',
              'rhoE = "20.0 * exp(-((x - 0.5)^2 + (y - 0.5)^2) / (0.1 * 0.1))"\n', text)
assert "heat_blob" not in text.split("[[sources]]")[1]
open(sys.argv[2], "w").write(text)
PY
(cd "$work/plugin" && "$prefix/bin/mallard" -i input.toml --kokkos-num-threads=2)
(cd "$work/expression" && "$prefix/bin/mallard" -i input.toml --kokkos-num-threads=2)
kind() {
    "$prefix/bin/mallard" info "$1" --format json | python3 -c 'import json, sys; print(json.load(sys.stdin)["kind"])'
}
n=0
for file in "$work/expression/solut/"*; do
    name=$(basename "$file")
    test "$(kind "$file")" = mesh && continue
    "$prefix/bin/mallard" diff "$file" "$work/plugin/solut/$name" > "$work/diff.txt" || {
        cat "$work/diff.txt"
        echo "the plugin's source and its expression differ in solut/$name"
        exit 1
    }
    n=$((n + 1))
done
test "$n" -gt 0 || { echo "mallard -i wrote no files in solut/"; exit 1; }
echo "the plugin's source and its expression wrote the same $n files, bit for bit"
awk '{ print } /^radius = 0.1$/ { print "radiuss = 0.2" }' "$work/plugin/input.toml" > "$work/plugin/misspelled.toml"
if (cd "$work/plugin" && "$prefix/bin/mallard" check misspelled.toml > "$work/check.txt" 2>&1); then
    cat "$work/check.txt"
    echo "mallard check accepted a key the plugin does not read"
    exit 1
fi
grep -q "radiuss" "$work/check.txt" || { cat "$work/check.txt"; echo "mallard check did not name the key"; exit 1; }
echo "mallard check refuses a key the plugin does not read"
