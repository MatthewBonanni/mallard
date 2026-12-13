#!/bin/sh
# Builds a CMake build tree (Makefiles, configured with CMAKE_EXPORT_COMPILE_COMMANDS) in several
# CI jobs: each compiles a share of the objects, and one links them.
#
#   tools/dev/build_share.sh compile BUILD SHARD SHARDS [TAR]   every SHARDS-th object from the SHARD-th,
#                                                               packed with its dependency file into TAR
#   tools/dev/build_share.sh unpack BUILD TAR...                objects of other jobs, newer than the sources
#   tools/dev/build_share.sh link BUILD SHARDS NAME             share 1, the other shares, then the build
#
# link runs in the job of share 1. Share k of the others is the artifact objects-NAME-k of the job
# NAME-objects-kofSHARDS in this run; a share whose job has not started yet is compiled here
# instead, so a job left in the queue holds up nothing. Needs gh, GH_TOKEN and jq.
set -eu
mode=$1
build=$2
shift 2

# Each object through its target's own makefile, without the targets' order, which would leave
# cores idle while a library's last objects compile. Objects include the sources of the
# external projects (ExternalProject), so their download steps come first.
projects() {
    grep -l -- '-stamp/[^ /:]*-download:' "$build"/CMakeFiles/*.dir/build.make 2> /dev/null || true
}
sources() {
    projects | while read -r f; do
        grep -o '^[^ ]*-stamp/[^ /:]*-download:' "$f" | tr -d : | sort -u |
        while read -r t; do (cd "$build" && make -s -f "${f#"$build"/}" "$t"); done
    done
}
objects() {
    jq -r '.[].output' "$build/compile_commands.json" | LC_ALL=C sort | awk -v n="$2" -v i="$1" 'NR % n == i % n'
}
compile() {
    objects "$1" "$2" > "$build/objects-$1.txt"
    echo "share $1 of $2: $(wc -l < "$build/objects-$1.txt") of $(jq length "$build/compile_commands.json") objects"
    (cd "$build" && while read -r o; do echo "${o%%.dir/*}.dir/build.make $o"; done < "objects-$1.txt" |
        xargs -n 2 -P "$(getconf _NPROCESSORS_ONLN)" make -f)
}
# Unpacked after the configure, the objects are newer than every source, so make only links (and
# compiles what the build regenerates every time)
unpack() {
    for t in "$@"; do tar -xmf "$t" -C "$build"; done
}

case $mode in
compile)
    sources
    compile "$1" "$2"
    if [ -n "${3:-}" ]; then
        (cd "$build" && while read -r o; do echo "$o"; if [ -f "$o.d" ]; then echo "$o.d"; fi; done < "objects-$1.txt" |
            tar -cf "$3" -T -)
        ls -l "$3"
    fi
    ;;
unpack)
    sources
    unpack "$@"
    ;;
link)
    shards=$1
    name=$2
    sources
    # The external projects build meanwhile: only the link needs them
    externals=$(projects | sed 's|.*/CMakeFiles/\(.*\)\.dir/build\.make$|\1|')
    if [ -n "$externals" ]; then
        # shellcheck disable=SC2086
        cmake --build "$build" -j "$(getconf _NPROCESSORS_ONLN)" --target $externals > "$build/externals.log" 2>&1 &
        externals_pid=$!
    fi
    compile 1 "$shards"
    dir=$(mktemp -d)
    api="repos/$GITHUB_REPOSITORY/actions/runs/$GITHUB_RUN_ID"
    pending=$(seq 2 "$shards")
    start=$(date +%s)
    while [ -n "$pending" ]; do
        artifacts=$(gh api --paginate "$api/artifacts?per_page=100" --jq '.artifacts[].name')
        jobs=$(gh api --paginate "$api/attempts/${GITHUB_RUN_ATTEMPT:-1}/jobs?per_page=100" \
                 --jq '.jobs[] | [.name, .status, .conclusion // ""] | @tsv')
        left=""
        for k in $pending; do
            job="$name-objects-${k}of$shards"
            if echo "$artifacts" | grep -qx "objects-$name-$k"; then
                echo "share $k: from $job"
                gh run download "$GITHUB_RUN_ID" -n "objects-$name-$k" -D "$dir/$k"
                continue
            fi
            state=$(echo "$jobs" | awk -F'\t' -v j="$job" '$1 == j { print $2, $3 }')
            case $state in
            "completed success") left="$left $k" ;;  # its artifact is not listed yet
            completed*) echo "::error::$job ended: $state"; exit 1 ;;
            in_progress*) left="$left $k" ;;
            *) echo "share $k: $job has not started (${state:-not created}), compiled here"; compile "$k" "$shards" ;;
            esac
        done
        pending=$left
        if [ -n "$pending" ]; then
            if [ $(( $(date +%s) - start )) -gt 7200 ]; then echo "::error::no objects from shares$pending"; exit 1; fi
            sleep 30
        fi
    done
    if [ -n "$externals" ]; then
        status=0
        wait "$externals_pid" || status=$?
        cat "$build/externals.log"
        [ "$status" = 0 ]
    fi
    find "$dir" -name '*.tar' -exec tar -xmf {} -C "$build" \;
    cmake --build "$build" -j "$(getconf _NPROCESSORS_ONLN)" -- -k
    ;;
*)
    echo "usage: $0 compile|unpack|link BUILD ..." >&2
    exit 2
    ;;
esac
