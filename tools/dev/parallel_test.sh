#!/bin/sh
# Runs a GoogleTest suite as several processes at once, for CI jobs whose suite would use
# only some of the runner's cores: the tests the job selects (GTEST_FILTER, if set) are split
# into one piece per worker of about equal duration by TIMES (tools/dev/test_split.py), and
# the pieces run at once. Every selected test runs once. Each piece's output follows when all
# are done, a failed piece's outside a collapsed group, and a closing line names each failed
# piece's failed tests (or, if it names none, the last test it started); with
# MALLARD_TEST_XML set, a failed piece's filter is kept there as piece-N.filter. The exit
# status is 1 if any piece failed.
#
#   tools/dev/parallel_test.sh WORKERS TIMES COMMAND [ARG...]
workers=$1
times=$2
shift 2
[ "$workers" -ge 1 ] || workers=1
if [ -n "${GTEST_TOTAL_SHARDS:-}" ]; then
    echo "parallel_test.sh: googletest's sharding is not supported; select a shard with GTEST_FILTER" >&2
    exit 1
fi
here=$(dirname "$0")
logs=$(mktemp -d)
export logs
# The listing writes no JUnit report
env -u MALLARD_TEST_XML "$@" --gtest_list_tests > "$logs/tests.txt" || { cat "$logs/tests.txt"; exit 1; }
python3 "$here/test_split.py" split "$times" "$workers" < "$logs/tests.txt" > "$logs/pieces.txt" || exit 1
pieces=$(wc -l < "$logs/pieces.txt" | tr -d ' ')
export pieces
p=0
while IFS= read -r filter; do
    printf '%s\n' "$filter" > "$logs/$p.filter"
    p=$((p + 1))
done < "$logs/pieces.txt"
echo "$pieces pieces at once"

seq 0 $((pieces - 1)) | xargs -P "$workers" -I{} sh -c '
    p=$1
    shift
    start=$(date +%s)
    if [ "$pieces" = 1 ]; then
        "$@" > "$logs/$p.log" 2>&1
    else
        "$@" --gtest_filter="$(cat "$logs/$p.filter")" > "$logs/$p.log" 2>&1
    fi
    status=$?
    echo "$status" > "$logs/$p.status"
    echo "piece $((p + 1)) of $pieces: exit status $status after $(($(date +%s) - start)) s"
' sh {} "$@"

failed=""
summary=""
p=0
while [ "$p" -lt "$pieces" ]; do
    if [ "$(cat "$logs/$p.status" 2> /dev/null)" = 0 ]; then
        echo "::group::Piece $((p + 1)) of $pieces"
        cat "$logs/$p.log"
        echo "::endgroup::"
    else
        echo "== Piece $((p + 1)) of $pieces (failed)"
        cat "$logs/$p.log"
        failed="$failed $((p + 1))"
        tests=$(sed -n 's/^\[  FAILED  \] \(.*\) ([0-9]* ms)$/\1/p' "$logs/$p.log" | tr '\n' ' ' | sed 's/ $//')
        [ -n "$tests" ] || tests="none failed; the last started was $(sed -n 's/^\[ RUN      \] //p' "$logs/$p.log" | tail -n 1)"
        summary="$summary
Piece $((p + 1)) of $pieces (exit status $(cat "$logs/$p.status" 2> /dev/null)): $tests"
        if [ -n "${MALLARD_TEST_XML:-}" ]; then
            cp "$logs/$p.filter" "$MALLARD_TEST_XML/piece-$((p + 1)).filter"
            summary="$summary
  its filter: $MALLARD_TEST_XML/piece-$((p + 1)).filter"
        fi
    fi
    p=$((p + 1))
done
rm -rf "$logs"
if [ -n "$failed" ]; then
    echo "Failed pieces:$failed$summary"
    exit 1
fi
