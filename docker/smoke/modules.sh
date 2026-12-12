#!/usr/bin/env bash
# Loads and unloads the modulefile of the portable binaries (docker/archive.sh) with each module system whose
# bash init script is given (Lmod, Environment Modules), from where the archive is unpacked:
#
#   modules.sh PREFIX INIT...
set -euo pipefail

prefix=$1
shift
[ $# -gt 0 ] || { echo "modules.sh: no module system" >&2; exit 2; }
for init in "$@"; do
    (
        # The init scripts read unset variables
        set +u
        # shellcheck source=/dev/null
        source "$init"
        module use "$prefix/share/modulefiles"
        module load mallard
        [ "$(command -v mallard)" = "$prefix/bin/mallard" ] || { echo "modules.sh: $init: mallard is $(command -v mallard)" >&2; exit 1; }
        [ "$MALLARD_SHARE" = "$prefix/share/mallard" ] || { echo "modules.sh: $init: MALLARD_SHARE=$MALLARD_SHARE" >&2; exit 1; }
        mallard --version
        module unload mallard
        ! command -v mallard > /dev/null || { echo "modules.sh: $init: mallard on PATH after unload" >&2; exit 1; }
        echo "modules.sh: $init: loaded and unloaded"
    )
done
