#!/bin/bash
# run.sh PVBATCH CASE_DIR... : for each case run by make_cases.py, each file of FILES (default: the VTKHDF series,
# XDMF and PVTU series indexes) and task of TASKS (default: field probe average), REPEATS (default 3) fresh
# processes of read_mallard.py (the mallard package and library of the environment: PYTHON, PYTHONPATH,
# MALLARD_LIBRARY) and of read_pvbatch.py, one thread each. The probe's point comes from read_mallard.py point.
# CSV on stdout: case,file,task,tool,repeat,seconds in the script,checksum,wall s,peak RSS kB (/usr/bin/time:
# GNU on Linux, BSD on macOS). Values saved to npy/ for comparison (benchmarks/README.md).
set -u
PVBATCH=$1; shift
HERE=$(cd "$(dirname "$0")" && pwd)
N=${REPEATS:-3}
PYTHON=${PYTHON:-python3}
export OMP_NUM_THREADS=1 VTK_SMP_MAX_THREADS=1
mkdir -p npy

# Prints "TIME <wall s> <peak RSS kB>" after the command's own output
timed() {
  if [ "$(uname)" = Darwin ]; then
    local log; log=$(mktemp)
    /usr/bin/time -l "$@" 2> "$log"
    awk '/ real /{w=$1} /maximum resident set size/{m=int($1/1024)} END{print "TIME", w, m}' "$log"
    grep -v -e ' real ' -e 'resident set size' -e '^ *[0-9]*  [a-z]' "$log" >&2
    rm -f "$log"
  else
    /usr/bin/time -f "TIME %e %M" "$@"
  fi
}

for dir in "$@"; do
  case=$(basename "$dir")
  for file in ${FILES:-vtkhdf.vtkhdf xdmf.xmf pvtu.pvd}; do
    path=$(realpath "$dir/$file")
    point=$("$PYTHON" "$HERE/read_mallard.py" "$path" point | sed -n 's/^POINT //p')
    for task in ${TASKS:-field probe average}; do
      for tool in mallard pvbatch; do
        if [ $tool = mallard ]; then cmd=("$PYTHON" "$HERE/read_mallard.py"); else
          cmd=("$PVBATCH" --force-offscreen-rendering "$HERE/read_pvbatch.py"); fi
        for i in $(seq "$N"); do
          out=$( { timed "${cmd[@]}" "$path" $task --point "$point" \
                   --npy "npy/${case}_${file%%.*}_${task}_${tool}.npy"; } 2>&1 )
          read -r _ t check <<< "$(grep '^READ' <<< "$out" | tail -1)"
          read -r _ wall rss <<< "$(grep '^TIME' <<< "$out" | tail -1)"
          echo "$case,$file,$task,$tool,$i,${t:-failed},${check:-},$wall,$rss"
        done
      done
    done
  done
done
