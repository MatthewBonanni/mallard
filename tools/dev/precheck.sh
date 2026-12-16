#!/bin/sh
# The checks of CI's first job, in seconds and without a build, on what the branch would
# land: its merge into origin/main, which also has to be free of conflicts. Run it before
# asking for a CI run. ci.yml's changelog job runs it too, so the two stay the same.
#
#   tools/dev/precheck.sh [BASE]     (BASE: default origin/main)
#
# PRECHECK_SKIP_CHANGELOG=1 leaves out the changelog fragment check (CI does it itself,
# where a no-changelog label can waive it). PYTHON is the python to use (default python3);
# the two workflow checks need PyYAML.
set -u
repo=$(git rev-parse --show-toplevel) || exit 1
cd "$repo" || exit 1
base=${1:-origin/main}
python=${PYTHON:-python3}
failed=""

run() {
    name=$1
    shift
    if [ -n "${GITHUB_ACTIONS:-}" ]; then echo "::group::$name"; else echo "== $name"; fi
    "$@" || failed="$failed
  $name"
    if [ -n "${GITHUB_ACTIONS:-}" ]; then echo "::endgroup::"; fi
}

# The tree of the merge, checked out where the checks run
dir=$repo
if [ "$(git rev-parse HEAD)" != "$(git rev-parse "$base")" ]; then
    echo "== merges into $base"
    if merge=$(git merge-tree --write-tree --name-only --no-messages "$base" HEAD); then
        # A throwaway commit of the merge (CI runners have no git identity)
        commit=$(GIT_AUTHOR_NAME=precheck GIT_AUTHOR_EMAIL=precheck@localhost GIT_COMMITTER_NAME=precheck \
            GIT_COMMITTER_EMAIL=precheck@localhost git commit-tree -p "$base" -p HEAD -m precheck \
            "$(echo "$merge" | head -n 1)") || exit 1
        dir=$(mktemp -d)
        trap 'git -C "$repo" worktree remove --force "$dir"' EXIT
        git worktree add -q --detach "$dir" "$commit" || exit 1
    else
        echo "conflicts in:"
        echo "$merge" | sed -n '2,$s/^/  /p'
        failed="$failed
  merges into $base"
    fi
fi

checks() {
    cd "$dir" || return 1
    if "$python" -c 'import yaml' 2> /dev/null; then
        run "workflow triggers" "$python" tools/dev/check_workflow_triggers.py
        run "support matrix names every CI job" "$python" tools/dev/check_support_matrix.py
        run "CI runs the tests on the docs they read" "$python" tools/dev/check_tested_docs.py
    else
        echo "== workflow triggers, support matrix, docs the tests read: skipped (no PyYAML; PYTHON= a python with it)"
    fi
    run "spelling" "$python" tools/dev/check_spelling.py
    run "sources naming the Riemann solvers listed in mallard_no_contraction" sh -c 'listed=$(find src test -name CMakeLists.txt -not -path "src/external/*" -exec sed -n "/mallard_no_contraction(/,/)/p" {} +); for f in $(grep -rl "riemann::" --include="*.cpp" src test | grep -v "^src/external/"); do echo "$listed" | grep -qw "$(basename "$f")" || { echo "$f inlines the Riemann solvers: list it in mallard_no_contraction"; exit 1; }; done'
    run "host copies of subviews contiguous on GPUs" "$python" tools/dev/check_subview_copies.py
    run "subview copy check" "$python" tools/dev/check_subview_copies_test.py
    if "$python" -c 'import matplotlib' 2> /dev/null; then
        run "figure legends clear of the data" "$python" tools/docs/figstyle_test.py
    else
        echo "== figure legends clear of the data: skipped (no matplotlib; PYTHON= a python with it)"
    fi
    run "CI's test splitting" "$python" tools/dev/test_split_test.py
    run "release manifest" "$python" tools/dev/release_manifest_test.py
    run "key catalog merge and build requirements" "$python" tools/dev/input_catalog_test.py
    run "documented input keys and defaults" "$python" tools/dev/input_catalog.py docs
    run "typed configs match the key catalog" "$python" tools/dev/input_config.py --check
    run "documented choices check" "$python" tools/dev/input_catalog_test.py
    run "TOML snippets of the docs" "$python" tools/dev/check_doc_toml.py
    run "lists of the docs on the website" "$python" tools/dev/check_doc_lists.py
    run "links between the docs" "$python" tools/dev/check_doc_links.py
    run "\"Used in\" lines of the guide" "$python" tools/docs/used_in.py --check
    run "feature matrix" "$python" tools/docs/feature_matrix.py --check
    run "C++ API reference" "$python" tools/docs/cpp_api.py --check
    run "Python API reference" "$python" tools/docs/python_api.py --check
    run "API references' checks" "$python" tools/docs/api_reference_test.py
    run "code of the API guides from examples/api" "$python" tools/docs/api_examples.py --check
    run "campaign key tables of the guide" "$python" tools/docs/campaign_keys.py --check
    cd "$repo" || return 1
}
if [ -z "$failed" ]; then checks; fi
if [ "${PRECHECK_SKIP_CHANGELOG:-}" != 1 ]; then
    run "changelog fragment" "$python" tools/dev/changelog.py check "$base"
fi

if [ -n "$failed" ]; then
    echo "precheck failed:$failed"
    exit 1
fi
echo "precheck passed"
