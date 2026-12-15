#!/usr/bin/env bash
# Writes OUTDIR/mallard-<version>-src.tar.gz (and its .sha256): the tracked files at HEAD and, under
# external/, the sources of every library cmake/dependencies.cmake pins, so that the archive configures
# and builds without network access (docs/installation.md#dependencies). Used by release.yml.
#
#   tools/dev/source_archive.sh VERSION OUTDIR
set -euo pipefail

version=$1
out=$(mkdir -p "$2" && cd "$2" && pwd)
root=$(git rev-parse --show-toplevel)
name=mallard-$version
stage=$(mktemp -d)
trap 'rm -rf "$stage"' EXIT

git -C "$root" archive --prefix="$name/" HEAD | tar -x -C "$stage"
cmake -DDESTINATION="$stage/$name/external" -P "$root/cmake/dependencies.cmake"
tar -C "$stage" -czf "$out/$name-src.tar.gz" "$name"
(cd "$out" && shasum -a 256 "$name-src.tar.gz" > "$name-src.tar.gz.sha256")
echo "source_archive.sh: $out/$name-src.tar.gz ($(wc -c < "$out/$name-src.tar.gz") bytes)"
