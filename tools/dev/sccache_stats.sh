#!/bin/sh
# sccache's statistics, then why its cache writes failed, if any did (ci.yml logs them to
# SCCACHE_ERROR_LOG)
sccache --show-stats
log=${SCCACHE_ERROR_LOG:-/tmp/sccache.log}
if [ -f "$log" ] && grep -q 'Error executing cache write' "$log"; then
    echo "Failed cache writes, by error:"
    sed -n 's/.*Error executing cache write: //p' "$log" | sed -E 's/[0-9a-f]{16,}/<hash>/g' | cut -c1-300 |
        sort | uniq -c | sort -rn | head -5
fi
