#!/bin/bash
# Runs a command with a cap on its total memory, and optionally a time limit.
#
#   experiments/run_capped.sh [-m MEMORY] [-t SECONDS] [-n NAME] [--] COMMAND [ARGS...]
#
#   -m MEMORY    the cap (default 45G; suffixes K, M, G as for systemd)
#   -t SECONDS   kill the command after this time (default: no limit)
#   -n NAME      the name of the systemd unit (default: from the command and the process id);
#                two runs at the same time need different names
#
# Examples (from the root of the repository):
#   experiments/run_capped.sh .venv/bin/python experiments/my_search.py
#   experiments/run_capped.sh -m 20G -t 3600 -n rank4 .venv/bin/python experiments/my_search.py --det 400
# From a notebook:
#   subprocess.run(["experiments/run_capped.sh", "-m", "20G", ".venv/bin/python", "experiments/my_search.py"])
#
# The command runs in its own cgroup (systemd-run --user --scope, no sudo needed). The cap counts the command
# and all the processes it starts together, e.g. the workers of ChamberTracer(threads=...); a limit of the
# address space (ulimit -v, RLIMIT_AS) is per process and does not. Swap is switched off for the group, so it
# is killed at the cap instead of slowing the machine down.
#
# At the cap the kernel kills a process of the group, usually the largest one, and the others go on
# (OOMPolicy=continue; by default systemd would terminate the whole group, with exit code 143):
#   - the main process: the shell prints "Killed" and the exit code is 137;
#   - a worker of the tracer: the tracer raises "A worker process of the tracer has died", which a script
#     running several lattices can catch to go on with the next one.
# In both cases the results held in memory are lost: write them to a file as they come (e.g. one JSON line
# for each lattice), not at the end.
#
# The exit code is that of the command (124: stopped by the time limit; 137: killed). A summary is printed
# to stderr: the exit code, the time, the peak memory of the group, and whether the cap was hit. At the end
# everything left in the group (e.g. orphaned workers) is killed, also after Ctrl-C.
#
# While it runs:  systemctl --user status NAME.scope   shows the processes and the memory of the group.
#
# This is the hard limit. The limits of the tracer (max_walls, max_vertices, max_seconds) stop a run early
# with a partial result, but they cannot interrupt a single search inside C++: use both.

set -u
memory=45G
seconds=
name=

usage() {
    sed -n '2,10p' "$0" | sed 's/^# \{0,1\}//' >&2
    exit 2
}

while getopts "m:t:n:h" opt; do
    case $opt in
        m) memory=$OPTARG ;;
        t) seconds=$OPTARG ;;
        n) name=$OPTARG ;;
        *) usage ;;
    esac
done
shift $((OPTIND - 1))
[ $# -ge 1 ] || usage
command -v systemd-run > /dev/null || { echo "run_capped: systemd-run not found" >&2; exit 2; }

# A unit name may contain letters, digits and : _ . - only
[ -n "$name" ] || name="capped-$(basename "$1")-$$"
unit=$(printf '%s' "$name" | tr -c 'A-Za-z0-9:_.-' '-')

command=("$@")
[ -z "$seconds" ] || command=(timeout -k 5 "$seconds" "${command[@]}")

report=$(mktemp)
cleanup() {
    systemctl --user stop "$unit.scope" 2> /dev/null
    systemctl --user reset-failed "$unit.scope" 2> /dev/null
    rm -f "$report"
}
trap cleanup EXIT
trap 'exit 130' INT TERM

# Inside the group: run the command, then record the peak memory of the group and the number of its processes
# killed at the cap (this small shell is in the group too, and reads its counters before the group disappears)
inner='
"$@"
code=$?
group=/sys/fs/cgroup$(cut -d: -f3- /proc/self/cgroup)
{
    echo "peak=$(cat "$group/memory.peak" 2> /dev/null)"
    echo "killed=$(awk "\$1 == \"oom_kill\" { print \$2 }" "$group/memory.events" 2> /dev/null)"
} > "$RUN_CAPPED_REPORT"
exit $code'

SECONDS=0
RUN_CAPPED_REPORT=$report systemd-run --user --scope -q --unit="$unit" \
    -p MemoryMax="$memory" -p MemorySwapMax=0 -p OOMPolicy=continue \
    bash -c "$inner" run_capped "${command[@]}"
code=$?

peak=$(sed -n 's/^peak=//p' "$report")
killed=$(sed -n 's/^killed=//p' "$report")
# Without a report (the small shell did not survive), ask systemd about the unit, if it still knows it
result=$(systemctl --user show "$unit.scope" -p Result --value 2> /dev/null)
summary="exit code $code"
case $code in
    124) [ -z "$seconds" ] || summary="$summary (stopped by the time limit of $seconds s)" ;;
    137) summary="$summary (killed)" ;;
esac
summary="$summary, $SECONDS s"
if [ -n "$peak" ]; then
    summary="$summary, peak memory $(awk -v b="$peak" 'BEGIN { printf "%.2f", b / 2^30 }') GB of $memory"
fi
if [ "$result" = oom-kill ] || { [ -z "$peak" ] && [ $code -eq 137 ]; }; then
    summary="$summary; THE MEMORY CAP of $memory WAS HIT"
elif [ "${killed:-0}" -gt 0 ] 2> /dev/null; then
    summary="$summary; THE MEMORY CAP WAS HIT: $killed process(es) killed by the kernel"
fi
echo "[run_capped $unit] $summary" >&2
exit $code
