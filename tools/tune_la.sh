#!/bin/bash
# Time GPU Lanczos settings on synthetic matrices, to compare cards and
# settings without real job files.
#
# Builds msieve at each VBITS from this source tree, generates matrices with
# the structure of a real NFS matrix (tools/synthmat.c, scaled from the
# profile of a C168 TD 110 matrix in tools/la_profile_td110.txt) and times
# each setting with bench_la.sh: warmup, a measurement window, then SIGTERM,
# which runs the Lanczos integrity check. Everything stays in one work
# directory; no job files are read or written.
#
# Usage:   tools/tune_la.sh [options]
#   -s SIZES  matrix sizes in millions of columns, each optionally SIZE@W
#             with W the sparse nonzeros per column in the matrix file
#             (default: the profile's 103.6, about TD 110; TD 70/90/130
#             give about 68/86/122). Default "7 14 25 35 45"
#   -v LIST   VBITS values (default "128 256")
#   -c LIST   settings (default "single single-colbits two two-colbits")
#   -A N=ARGS add setting N with -nc2 arguments ARGS (repeatable)
#   -T SECS   measurement window per run (default 90)
#   -W SECS   warmup per run (default 30)
#   -g N      GPU index (default 0)
#   -t N      msieve threads (default 8)
#   -o DIR    work directory (default bench/tune-<host>-<stamp>); in an
#             existing one the tune adds rows to its results.tsv and
#             appends to its environment.txt, and the follow-ups and
#             reruns only look at the new rows
#   -B DIR    use DIR/v<VBITS>/msieve instead of building
#   -k        keep the generated matrices
#   -m PCT    rerun close results (default 3; 0 = never): after each size,
#             every setting within PCT% of the fastest there, overall or
#             at its VBITS, runs once more if another is that close too
#   -P        skip rowbits and host_check follow-ups
#   -r DIR    only rewrite DIR/report.txt and DIR/la_defaults.txt from
#             DIR/results.tsv (an earlier or interrupted tune), then exit;
#             installs la_defaults.txt only with -L
#   -L DIR    install la_defaults.txt in DIR, next to the msieve built
#             there (default: this source tree; "none" to skip)
#
# Follow-ups: at each size and VBITS, the fastest eligible baseline (resident
# or streamed) is run again with rowbits=1; if the faster of the two still
# streams, it is run again with host_check=1. When a resident baseline wins,
# the fastest eligible baseline in the other copy mode (single_copy=1 vs. two
# copies) also gets the rowbits=1 (and, if still streaming, host_check=1)
# follow-up. When nothing fits, try
# single_copy=1 colbits=1 rowbits=1 host_check=1 (falling back to
# single_copy=1 colbits=1 host_check=1 if rowbits was skipped).
#
# Sizes that need more RAM or disk than is available are skipped, and a
# run whose matrix cannot fit on the card even when streamed is stopped and
# reported as NOFIT. At the default density a size needs about 0.45 GB of
# disk per million columns for the matrix (45M columns: ~20 GB) plus a
# checkpoint at shutdown, and at least 1.5x the matrix file in RAM. More is
# needed when the card is small, because blocks streamed from host memory
# are pinned there. Once msieve has planned its GPU layout, each run's peak
# (matrix, pinned streamed blocks and host vectors) is estimated. A run
# that would not fit with 2 GB to spare is stopped before it pins anything,
# and a run the kernel kills for lack of memory anyway is also reported as
# NORAM. Available RAM is the smaller of MemAvailable and the headroom under
# any cgroup (container) memory limit.
#
# Example: tools/tune_la.sh -s "7 14" -v 128 -T 60
# Results: DIR/results.tsv (one row per run), DIR/report.txt and
# DIR/la_defaults.txt (tools/tune_report.py, which needs python3). The
# report averages repeated runs, picks a setting at each size and VBITS
# (ties within 1% go to the smaller matrix), recommends one VBITS to build
# for all sizes, and gives the settings by fit ratio: MB needed over MB
# for sparse blocks in msieve's "GPU memory:" line with single_copy=1
# alone, above 1 when the unpacked matrix streams. la_defaults.txt holds
# the same choices as rules on the fit ratio. The tune installs it next to
# ./msieve in this source tree (-L), where -nc2 reads it and uses it for the
# storage flags not given on its command line; the file it replaces is kept
# as la_defaults.txt.prev, and a tune where nothing ran installs nothing.
# Each run
# records msieve's peak resident memory and the host memory it took (the
# largest drop in available RAM during the run, which includes pinned
# buffers; other programs' use shows up there too). The run directories
# under DIR/job/bench keep each msieve log; the matrices are deleted after
# each size, or when the tune is interrupted, unless -k.

sizes="7 14 25 35 45"
vbits="128 256"
configs="single single-colbits two two-colbits"
window=90
warmup=30
gpu=0
threads=8
out=""
bindir=""
keep=0
extra=""
rerun_pct=3
followups=1
report_only=""
install_dir=""
declare -A SETTING=(
    [single]="single_copy=1"
    [single-colbits]="single_copy=1 colbits=1"
    [two]=""
    [two-colbits]="colbits=1"
)

while getopts "s:v:c:A:T:W:g:t:o:B:km:Pr:L:h" opt; do
    case $opt in
        s) sizes=$OPTARG ;;
        v) vbits=$OPTARG ;;
        c) configs=$OPTARG ;;
        A) SETTING[${OPTARG%%=*}]=${OPTARG#*=}
           extra="$extra ${OPTARG%%=*}" ;;
        T) window=$OPTARG ;;
        W) warmup=$OPTARG ;;
        g) gpu=$OPTARG ;;
        t) threads=$OPTARG ;;
        o) out=$OPTARG ;;
        B) bindir=$(realpath -- "$OPTARG") ;;
        k) keep=1 ;;
        m) rerun_pct=$OPTARG ;;
        P) followups=0 ;;
        r) report_only=$OPTARG ;;
        L) install_dir=$OPTARG ;;
        *) sed -n '2,/^$/s/^# \{0,1\}//p' "$0"; exit 1 ;;
    esac
done
repo=$(cd "$(dirname "$0")/.." && pwd)
report_py=$repo/tools/tune_report.py
command -v python3 > /dev/null || {
    echo "error: the tune needs python3 for its report ($report_py)"; exit 1; }

# Copy $1/la_defaults.txt to $install_dir, next to the msieve built there,
# keeping the file it replaces as la_defaults.txt.prev. Prints what it did.
install_defaults() {
    local src=$1/la_defaults.txt dest vb built
    [ -n "$install_dir" ] && [ "$install_dir" != none ] || return 0
    dest=$install_dir/la_defaults.txt
    # rules need a single_copy=1 run that logged its GPU memory plan
    if ! grep -q '^rule ' "$src" 2>/dev/null; then
        echo "la_defaults.txt has no rules (nothing ran, or no single_copy=1 run logged a GPU memory plan); not installed in $install_dir"
        return 0
    fi
    [ -d "$install_dir" ] || { echo "error: cannot install la_defaults.txt: no directory $install_dir"; return 1; }
    if [ -f "$dest" ] && ! cmp -s "$src" "$dest"; then
        cp -p "$dest" "$dest.prev" || return 1
        echo "kept the previous $dest as la_defaults.txt.prev"
    fi
    cp "$src" "$dest" || return 1
    vb=$(awk '$1 == "recommended_vbits" { print $2 }' "$src")
    echo "installed $dest: msieve -nc2 there uses it for the storage flags not given"
    # the VBITS the build there was made with, from the Makefile's stamp
    built=$(sed -n 's/.*VBITS=\([0-9]*\).*/\1/p' "$install_dir/cub/.build_config" 2>/dev/null)
    if [ -n "$built" ] && [ "$built" != "$vb" ]; then
        echo "note: the msieve in $install_dir was built with VBITS=$built; the tune recommends $vb:" \
            "make clean && $(sed -n 's/^build //p' "$src")"
    fi
}

if [ -n "$report_only" ]; then
    [ -f "$report_only/results.tsv" ] || { echo "error: no $report_only/results.tsv"; exit 1; }
    python3 -I "$report_py" report "$report_only" || exit 1
    install_defaults "$report_only"
    exit
fi
install_dir=${install_dir:-$repo}
if [ "$install_dir" != none ]; then
    [ -d "$install_dir" ] || { echo "error: -L: no directory $install_dir"; exit 1; }
    install_dir=$(cd "$install_dir" && pwd)
fi
[[ $rerun_pct =~ ^[0-9]+([.][0-9]+)?$ ]] || { echo "error: -m takes a percentage"; exit 1; }
configs="$configs$extra"
for c in $configs; do
    [ -n "${SETTING[$c]+x}" ] || { echo "error: unknown setting $c"; exit 1; }
done

profile=$repo/tools/la_profile_td110.txt
host=$(hostname -s)
out=${out:-$repo/bench/tune-$host-$(date +%Y%m%d-%H%M%S)}
mkdir -p "$out/job" || exit 1
out=$(cd "$out" && pwd)
log() { echo "$(date +%T) $*" | tee -a "$out/tune.log"; }
export CUDA_DEVICE_ORDER=PCI_BUS_ID

# bench_la.sh's run directories (bench/NAME-YYYYMMDD-HHMMSS) for setting
# name $1, relative to the job directory
stamp_glob='[0-9][0-9][0-9][0-9][0-9][0-9][0-9][0-9]-[0-9][0-9][0-9][0-9][0-9][0-9]'
run_dirs() {
    (cd "$out/job" && for d in bench/"$1"-$stamp_glob; do [ -d "$d" ] && echo "$d"; done)
}
# the current run's msieve, identified by its working directory and run
# directory, so other tunes and msieve jobs are never touched
run_pids() {
    local p
    [ -n "$run" ] || return
    for p in /proc/[0-9]*; do
        [ "$p/cwd" -ef "$out/job" ] &&
            tr '\0' '\n' 2>/dev/null < "$p/cmdline" | grep -qxF -- "$run/msieve.dat" &&
            echo "${p#/proc/}"
    done
}
stop_run() {
    local p
    for p in $(run_pids); do kill -"$1" "$p" 2>/dev/null; done
}

# This process's cgroup directory: cgroup v2, else the v1 memory hierarchy.
# Prints "DIR ROOT V" (V = 2 or 1), nothing if neither is readable.
cg_dir() {
    local p
    p=$(awk -F: '$1 == "0" && $2 == "" { print $3; exit }' /proc/self/cgroup 2>/dev/null)
    if [ -n "$p" ] && [ -r /sys/fs/cgroup/cgroup.controllers ]; then
        echo "/sys/fs/cgroup${p%/} /sys/fs/cgroup 2"
        return
    fi
    p=$(awk -F: '$2 ~ /(^|,)memory(,|$)/ { print $3; exit }' /proc/self/cgroup 2>/dev/null)
    [ -n "$p" ] && [ -d /sys/fs/cgroup/memory ] &&
        echo "/sys/fs/cgroup/memory${p%/} /sys/fs/cgroup/memory 1"
}
# MB that can still be used under cgroup memory limits (the tightest of
# this cgroup and its ancestors, page cache counted as free); empty if
# there is no limit. In a container the root is the container's cgroup.
cg_headroom() {
    local d root v lim cur rec h best=""
    read -r d root v <<< "$(cg_dir)"
    [ -n "$d" ] || return
    while :; do
        if [ "$v" = 2 ]; then
            lim=$(cat "$d/memory.max" 2>/dev/null)
            [ "$lim" = max ] && lim=""
            cur=$(cat "$d/memory.current" 2>/dev/null)
            # %.0f: an old mawk prints integers past 2^31 as 4.8e+09,
            # which bash arithmetic cannot read
            rec=$(awk '$1 == "active_file" || $1 == "inactive_file" { s += $2 } END { printf "%.0f", s }' \
                "$d/memory.stat" 2>/dev/null)
        else
            lim=$(cat "$d/memory.limit_in_bytes" 2>/dev/null)
            # no limit reads as about 2^63
            [ -n "$lim" ] && [ "${#lim}" -ge 19 ] && lim=""
            cur=$(cat "$d/memory.usage_in_bytes" 2>/dev/null)
            rec=$(awk '$1 == "total_active_file" || $1 == "total_inactive_file" { s += $2 } END { printf "%.0f", s }' \
                "$d/memory.stat" 2>/dev/null)
        fi
        if [ -n "$lim" ] && [ -n "$cur" ]; then
            h=$(( (lim - cur + rec) / 1048576 ))
            if [ -z "$best" ] || [ "$h" -lt "$best" ]; then best=$h; fi
        fi
        [ "$d" = "$root" ] || [ "${d#"$root"/}" = "$d" ] && break
        d=${d%/*}
    done
    echo "$best"
}
# MB of RAM available: MemAvailable, or less under a cgroup limit
mem_avail() {
    local a h
    a=$(awk '/MemAvailable/ { print int($2 / 1024) }' /proc/meminfo)
    h=$(cg_headroom)
    if [ -n "$h" ] && [ "$h" -lt "$a" ]; then a=$h; fi
    echo "$a"
}
# MB msieve keeps free on the card while streaming, for nc2 arguments $1
gpu_margin() {
    case " $1 " in
        *" max_gpu_mem="*) echo 0 ;;
        *) if [ -e /dev/dxg ]; then echo 1536; else echo 256; fi ;;
    esac
}
# Peak host memory of a run in MB, once msieve has logged its GPU layout
# ("GPU memory:"); nothing before that. Prints "TOTAL MATRIX STREAMED
# VECTORS": the matrix as loaded, the blocks it will pin in host memory
# (what does not fit in the GPU budget once up to three staging buffers
# are set aside), and host vectors and work space, which measured 9.6-10.2
# bytes per column per VBITS/8. Calibrated on the 5070 at 25M and 35M
# (LANCZOS_OPTIMIZATION_NOTES.md, 2026-10-12), where it ran 0.5-1 GB high.
# Arguments: LOG VBITS MARGIN_MB
ram_estimate() {
    awk -v vb="$2" -v margin="$3" '
        /matrix is [0-9]+ x [0-9]+ \(/ && m == "" {
            s = $0; sub(/ MB\).*/, "", s); sub(/.*\(/, "", s); m = s + 0
            s = $0; sub(/.* x /, "", s); nc = s + 0 }
        /nonzeros per matrix block:/ { bnz = $NF + 0 }
        /GPU memory:/ { g = $0 }
        END {
            if (g == "" || m == "") exit
            s = g; sub(/.*vectors, /, "", s); avail = s + 0
            s = g; sub(/.*blocks \(/, "", s); need = s + 0
            streamed = 0
            if (need > avail) {
                budget = avail > margin ? avail - margin : 0
                streamed = need - budget + 3 * 1.1 * (bnz * 4 + nc * 4) / 1048576
                if (streamed > need) streamed = need
            }
            vec = 10.5 * nc * vb / 8 / 1048576
            printf "%d %d %d %d\n", m + streamed + vec, m, streamed, vec
        }' "$1" 2>/dev/null
}
# processes killed for lack of memory so far: this cgroup's count (which
# includes its descendants), else the whole system's; empty if unknown
oom_count() {
    local d root v n=""
    read -r d root v <<< "$(cg_dir)"
    if [ "$v" = 2 ]; then
        n=$(awk '$1 == "oom_kill" { print $2 }' "$d/memory.events" 2>/dev/null)
        # a container may only show its own cgroup, at the root
        [ -n "$n" ] || n=$(awk '$1 == "oom_kill" { print $2 }' "$root/memory.events" 2>/dev/null)
    elif [ "$v" = 1 ]; then
        n=$(awk '$1 == "oom_kill" { print $2 }' "$d/memory.oom_control" 2>/dev/null)
    fi
    [ -n "$n" ] || n=$(awk '$1 == "oom_kill" { print $2 }' /proc/vmstat 2>/dev/null)
    echo "$n"
}
run="" partial="" cur_mat=""
on_exit() {
    stop_run TERM
    [ -z "$partial" ] || rm -f "$partial"
    [ "$keep" = 1 ] || [ -z "$cur_mat" ] || rm -f "$cur_mat"
}
trap on_exit EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

# a tune run again in this directory appends, so the settings its
# earlier rows ran with stay on record
[ -s "$out/environment.txt" ] && printf '\nrun again in this directory:\n' >> "$out/environment.txt"
{
    echo "host: $host"
    date
    echo "source: $(git -C "$repo" describe --always --dirty 2>/dev/null)"
    nvidia-smi -i "$gpu" --query-gpu=name,memory.total,memory.used,driver_version,compute_cap,pcie.link.gen.max,pcie.link.width.max --format=csv
    if [ -e /dev/dxg ]; then echo "WDDM: yes (/dev/dxg)"; else echo "WDDM: no"; fi
    grep -E 'MemTotal|MemAvailable' /proc/meminfo
    h=$(cg_headroom)
    [ -n "$h" ] && echo "cgroup memory limit: $h MB still free under it"
    lscpu | grep -E 'Model name|^CPU\(s\)'
    uname -r
    echo "sizes: $sizes; VBITS: $vbits; window ${window}s, warmup ${warmup}s, -t $threads"
    echo "reruns within ${rerun_pct}%; rowbits/host_check follow-ups: $([ "$followups" = 1 ] && echo yes || echo no)"
    for c in $configs; do echo "setting $c: ${SETTING[$c]:-(defaults)}"; done
} 2>&1 | tee -a "$out/environment.txt"

# binaries
declare -A BIN
arch=$(nvidia-smi -i "$gpu" --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d ' .')
[ -d /usr/lib/wsl/lib ] && export LIBRARY_PATH=/usr/lib/wsl/lib${LIBRARY_PATH:+:$LIBRARY_PATH}
# the builds use the files git tracks: new source files have to be added
if [ -z "$bindir" ]; then
    untracked=$(git -C "$repo" ls-files --others --exclude-standard -- \
        '*.c' '*.h' '*.cu' '*.cuh' '*.cpp' 2>/dev/null | tr '\n' ' ')
    [ -z "$untracked" ] || log "warning: not built, since git does not track them" \
        "(git add them to include them): $untracked"
fi
for v in $vbits; do
    if [ -n "$bindir" ]; then
        BIN[$v]=$bindir/v$v/msieve
    else
        b=$out/build/v$v
        mkdir -p "$b"
        # tracked files, less any deleted from this checkout
        ( set -o pipefail
          cd "$repo" && git ls-files -z | while IFS= read -r -d '' f; do
              if [ -e "$f" ] || [ -L "$f" ]; then printf '%s\0' "$f"; fi
          done | tar --null -T - -cf - | tar -xf - -C "$b" ) || {
            log "copying the source tree failed"; exit 1; }
        log "building VBITS=$v for sm_$arch"
        (cd "$b" && make -j"$(nproc)" all CUDA="$arch" VBITS="$v") > "$b/build.log" 2>&1 || {
            log "build failed, see $b/build.log"; exit 1; }
        BIN[$v]=$b/msieve
    fi
    [ -x "${BIN[$v]}" ] || { log "error: no executable ${BIN[$v]}"; exit 1; }
done
gcc -O2 -fopenmp -o "$out/synthmat" "$repo/tools/synthmat.c" -lm || exit 1

# an LA-only job: the polynomials are never used, only parsed
n=1167984798111281975972139931059274579165801700195500732513291383783133049588151975645370374287852614884146888067442512219413748768010657572575384986457405973985247465176041951676954461208131403777
printf '%s\n' "$n" > "$out/job/worktodo.ini"
printf 'N %s\nSKEW 1\nR0 -2\nR1 1\nA0 %s\nA1 0\nA2 0\nA3 1\n' "$n" \
    1167984798111281975972139931059274579165801700195500732513291383783133049588151975645370374287852614884146888067442512219413748768010657572575384986457405973985247465176041951676954461208131403769 \
    > "$out/job/msieve.fb"

results=$out/results.tsv
if [ ! -f "$results" ]; then
    printf "size\tncols\tweight\tvbits\tsetting\tstatus\tdims_per_sec\teta_full\tms_per_iter\tsparse_mb\tstreamed_mb\tcopied_mib_per_iter\tpeak_vram_mib\tbase_vram_mib\trun_dir\tpeak_rss_mib\thost_mem_mib\tgpu_blocks_mb\tgpu_needed_mb\targs\n" > "$results"
else
    # from before the later columns: name them; older rows stay shorter
    for col in peak_rss_mib host_mem_mib gpu_blocks_mb gpu_needed_mb args; do
        head -1 "$results" | tr '\t' '\n' | grep -qxF "$col" || sed -i "1s/\$/\t$col/" "$results"
    done
fi
# rows from an earlier tune in this directory, which the follow-ups and
# reruns leave out (tune_report.py skips blank lines too)
first_row=$(awk 'NR > 1 && NF' "$results" | wc -l)
gthreads=$(nproc); [ "$gthreads" -gt 16 ] && gthreads=16
pweight=$(awk 'NR == 2 { printf "%.2f", $4 / $3 }' "$profile")

# Time setting $5 at VBITS $4 on size $1 ($2 columns, $3 nonzeros per
# column) with bench_la.sh and append its row to results.tsv; $6 is a note
# for the log. Sets the global $run, which the exit trap uses to stop this
# run's msieve.
run_setting() {
    local label=$1 ncols=$2 weight=$3 v=$4 c=$5 why=${6:+ ($6)}
    local name=$label-v$v-$c before oom0 avail0 bpid nofit noram est est_m est_s est_v
    local mpid rss amin margin alive h a host_mem oom1 row st rate eta gblocks gneed
    log "$label VBITS=$v $c: ${SETTING[$c]:-(defaults)}$why"
    # run directories left by an earlier tune in this -o
    before=$(run_dirs "$name")
    oom0=$(oom_count) avail0=$(mem_avail)
    (cd "$out/job" && "$repo/bench_la.sh" -d "$label" -b "${BIN[$v]}" \
        -a "${SETTING[$c]}" -T "$window" -W "$warmup" -g "$gpu" \
        -n "$name" -- -t "$threads") >> "$out/runs.log" 2>&1 &
    bpid=$!
    # with no layout that fits, msieve tries to load the whole
    # matrix; under WDDM that pages GPU memory instead of failing.
    # The log is checked once more after the run has ended.
    nofit=0 noram="" est="" run="" mpid="" rss=0 amin=$avail0
    margin=$(gpu_margin "${SETTING[$c]}")
    while :; do
        alive=0; kill -0 $bpid 2>/dev/null && alive=1
        [ -n "$run" ] || run=$(run_dirs "$name" | grep -vxF -e "$before" | tail -1)
        # peak memory: msieve's own (VmHWM), and the drop in
        # available RAM, which also counts its pinned buffers
        if [ -z "$mpid" ] || [ ! -d "/proc/$mpid" ]; then mpid=$(run_pids | head -1); fi
        if [ -n "$mpid" ]; then
            h=$(awk '/^VmHWM:/ { print int($2 / 1024) }' "/proc/$mpid/status" 2>/dev/null)
            if [ -n "$h" ] && [ "$h" -gt "$rss" ]; then rss=$h; fi
        fi
        a=$(mem_avail)
        if [ "$a" -lt "$amin" ]; then amin=$a; fi
        if [ -n "$run" ] && grep -qs 'cannot stream the matrix' "$out/job/$run/msieve.log"; then
            nofit=1
            stop_run KILL
            break
        fi
        # once msieve has planned its GPU layout, and before it
        # pins the streamed blocks, stop a run whose peak would not
        # fit in the RAM that was available when it started, with
        # 2 GB to spare (the drop in available RAM ran up to 1.2 GB
        # above the estimate in calibration)
        if [ -z "$est" ] && [ -n "$run" ]; then
            read -r est est_m est_s est_v <<< \
                "$(ram_estimate "$out/job/$run/msieve.log" "$v" "$margin")"
            if [ -n "$est" ] && [ $(( est + 2048 )) -gt "$avail0" ]; then
                # a layout that cannot fit on the card at all is NOFIT
                sleep 1
                if grep -qs 'cannot stream the matrix' "$out/job/$run/msieve.log"; then
                    nofit=1
                else
                    noram="needs ~$est MB at its peak (matrix $est_m, streamed blocks $est_s, vectors $est_v), $avail0 MB available"
                fi
                stop_run KILL
                break
            fi
        fi
        [ $alive = 1 ] || break
        sleep 1
    done
    wait $bpid
    host_mem=$(( avail0 - amin ))
    [ "$host_mem" -ge 0 ] || host_mem=0
    oom1=$(oom_count)
    # this run's row, matched by name and run directory
    row=""
    [ -n "$run" ] && row=$(awk -F'\t' -v n="$name" -v d="$run" '$2 == n && $13 == d' \
        "$out/job/bench/results.tsv" 2>/dev/null | tail -1)
    [ -n "$row" ] ||
        row=$(printf 'x\t%s\tx\tx\tFAIL\t-\t-\t-\t-\t-\t-\tx\t%s\t-\t-' "$name" "${run:--}")
    st=$(printf '%s\n' "$row" | cut -f5)
    [ "$nofit" = 1 ] && st=NOFIT
    if [ -n "$noram" ]; then
        log "  stopped before pinning host memory: $noram"
        st=NORAM
    fi
    # killed for lack of host memory (by the kernel, not this script)
    if [ -n "$oom0" ] && [ -n "$oom1" ] && [ "$oom1" -gt "$oom0" ]; then
        log "  the kernel killed $(( oom1 - oom0 )) process(es) for lack of memory during this run"
        [ "$st" = FAIL ] && st=NORAM
    fi
    # A prebuilt binary (-B) may silently ignore colbits or rowbits. Only
    # credit it with a measurement when at least one block used the format.
    if [[ $st == OK && " ${SETTING[$c]} " == *" colbits=1 "* ]] &&
       ! grep -Eq 'packed CSR: [1-9][0-9]*/[0-9]+ blocks with [0-9]+(\.\.[0-9]+)?-bit columns' \
            "$out/job/$run/msieve.log"; then
        log "  skipping colbits measurement: no block reported using it"
        st=SKIP
    fi
    if [[ $st == OK && " ${SETTING[$c]} " == *" rowbits=1 "* ]] &&
       ! grep -Eq 'SpMV row bitstream: [1-9][0-9]*/' "$out/job/$run/msieve.log"; then
        log "  skipping rowbits measurement: no block reported using it"
        st=SKIP
    fi
    # msieve's GPU memory plan: MB for the sparse blocks, MB they need
    gblocks=- gneed=-
    if [ -n "$run" ]; then
        read -r h a <<< "$(sed -n 's/.*GPU memory: .* MB for vectors, \([0-9]*\) MB for sparse matrix blocks (\([0-9]*\) MB needed).*/\1 \2/p' \
            "$out/job/$run/msieve.log" 2>/dev/null | head -1)"
        [ -n "$a" ] && gblocks=$h gneed=$a
    fi
    printf '%s\n' "$row" | awk -F'\t' -v OFS='\t' -v lab="$label" -v nc="$ncols" \
        -v w="$weight" -v vb="$v" -v c="$c" -v st="$st" -v base="$out/job/" \
        -v rss="$rss" -v hm="$host_mem" -v gb="$gblocks" -v gn="$gneed" \
        -v args="${SETTING[$c]}" '
        { print lab, nc, w, vb, c, st, $6, $7, $8, $9, $14, $15, $10, $11,
                ($13 == "-" ? "-" : base $13), (rss > 0 ? rss : "-"), hm, gb, gn, args }' >> "$results"
    rate=$(printf '%s\n' "$row" | cut -f6); eta=$(printf '%s\n' "$row" | cut -f7)
    log "  $st: $rate dims/s, full run $eta, host memory ~$host_mem MB (msieve resident $rss MB${est:+, estimated $est MB})"
}

for spec in $sizes; do
    m=${spec%@*}
    w=""; [ "$spec" != "$m" ] && w=${spec#*@}
    weight=${w:-$pweight}
    ncols=$(awk -v m="$m" 'BEGIN { printf "%d", m * 1e6 + 0.5 }')
    label=${m}M${w:+w$w}
    read -r file_mb gen_mb run_mb <<< "$(awk -v c="$ncols" -v w="$weight" -v t="$gthreads" 'BEGIN {
        file = (c * w * 4 + c * 20) / 1048576
        printf "%d %d %d", file, (c * w * 4 + c * (4 * t + 64)) / 1048576, file * 1.5 }')"
    avail=$(mem_avail)
    disk=$(df -Pm "$out" | awk 'NR == 2 { print $4 }')
    need=$(( gen_mb > run_mb ? gen_mb : run_mb ))
    reason=""
    [ "$need" -gt "$avail" ] && reason="needs ~$need MB RAM, $avail MB available"
    [ $(( file_mb * 3 / 2 )) -gt "$disk" ] &&
        reason="${reason:+$reason; }needs ~$(( file_mb * 3 / 2 )) MB disk, $disk MB free"
    mat=$out/job/msieve.dat.mat.$label
    if [ -z "$reason" ] && [ ! -s "$mat" ]; then
        log "generating $label: $ncols columns, $weight nonzeros/column (~$file_mb MB)"
        # synthmat writes $mat.part and renames it when complete
        cur_mat=$mat partial=$mat.part
        OMP_NUM_THREADS=$gthreads "$out/synthmat" gen "$profile" "$mat" "$ncols" "${w:-0}" 1 \
            >> "$out/tune.log" 2>&1 || { reason="matrix generation failed"; rm -f "$partial"; }
        partial=""
    fi
    if [ -n "$reason" ]; then
        log "skipping $label: $reason"
        for v in $vbits; do for c in $configs; do
            printf "%s\t%s\t%s\t%s\t%s\tSKIP\t-\t-\t-\t-\t-\t-\t-\t-\t%s\t-\t-\t-\t-\t%s\n" "$label" "$ncols" "$weight" "$v" "$c" "$reason" "${SETTING[$c]}" >> "$results"
        done; done
        continue
    fi
    cur_mat=$mat
    for v in $vbits; do
        for c in $configs; do
            run_setting "$label" "$ncols" "$weight" "$v" "$c"
        done
        # Try rowbits on the fastest baseline, then host_check if the best
        # layout still streams.
        [ "$followups" = 1 ] || continue
        for step in 1 2 3; do
            f=$(python3 -I "$report_py" followup "$out" "$label" "$v" "$first_row") || break
            [ -n "$f" ] || break
            SETTING[${f%%$'\t'*}]=${f#*$'\t'}
            run_setting "$label" "$ncols" "$weight" "$v" "${f%%$'\t'*}" follow-up
        done
    done
    # a second run of the results close to the fastest, while the matrix
    # is still here (tools/tune_report.py repeats)
    if awk -v p="$rerun_pct" 'BEGIN { exit !(p > 0) }'; then
        mapfile -t again < <(python3 -I "$report_py" repeats "$out" "$label" "$rerun_pct" "$first_row")
        for line in "${again[@]}"; do
            # all from this tune, so already defined here
            IFS=$'\t' read -r v c _ <<< "$line"
            [ -n "$c" ] && [ -n "${SETTING[$c]+x}" ] && [ -n "${BIN[$v]+x}" ] || continue
            run_setting "$label" "$ncols" "$weight" "$v" "$c" "rerun, within ${rerun_pct}% of the fastest"
        done
    fi
    [ "$keep" = 1 ] || rm -f "$mat"
    cur_mat=""
done

# report.txt and la_defaults.txt
if python3 -I "$report_py" report "$out" > /dev/null; then
    log "done; report in $out/report.txt, settings for msieve in $out/la_defaults.txt"
    while IFS= read -r line; do log "$line"; done < <(install_defaults "$out")
    cat "$out/report.txt"
else
    log "the report failed; results are in $results (rerun it with -r $out)"
    exit 1
fi
