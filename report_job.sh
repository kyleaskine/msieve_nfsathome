#!/usr/bin/env bash
#
# report_job.sh -- build the NFS@Home forum post for a finished job and
#                  upload msieve.log to the NFS@Home pastebin.
#
# Usage:  ./report_job.sh [JOBNAME] [options]
#
#   JOBNAME        e.g. C170_2664_1354.  If omitted, read from ./jobname.txt
#                  (written by setup_job.sh), else the directory name.
#   -f FILE        log file to parse/paste (default msieve.log).  May be given
#                  more than once; files are concatenated in order -- use this
#                  when the Lanczos run happened on a remote box and you have
#                  its log separately.
#   -s             leave the job's status alone.  Otherwise, once its log is
#                  linked and every factor in the log is prime, the job is
#                  marked COMPLETED with postprocessor "NAME: p58 * p67 * p108"
#                  (the factor sizes from the log), unless it already is
#   -c             marks it COMPLETED too: the default since 2026-12-03, and
#                  accepted so older commands still work
#   -g NAME        override the GPU name (default: parsed from the log)
#   -n             don't upload anything (or change the status), just print
#                  the post
#   -p NAME        the name for the postprocessor field (default: the job's
#                  postprocessor field, up to any colon)
#   -q QUEUE       the job's queue: 14e, 15e, 15e_small, 16e, 16e_small or
#                  cuda (default: look for JOBNAME in all of them)
#   -r             upload the log even if the job already has one, and point
#                  the job at the new copy
#   -t             check the API key: look the job up, show its status, exit
#   -u URL         use this pastebin URL instead of uploading (the status is
#                  then left alone)
#   -h             help
#
# The log goes through the NFS@Home queue API
# (https://escatter11.fullerton.edu/nfs/queue_api.md), which also sets the
# job's pastebin field, so the status pages link to it.  If the job already
# has a log, the post links that one and nothing is uploaded (-r replaces it).
# That and the status and postprocessor fields, which it also sets (unless
# -s), are all a finished job needs.  The API key goes in ~/.config/nfsq/key,
# mode 600 (see nfs_api.sh).

set -uo pipefail

source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/nfs_api.sh" || exit 1

LOGS=()
GPU_OVERRIDE=""
NO_PASTE=0
TEST_KEY=0
REPLACE=0
COMPLETE=1
ASKED=0
POSTPROC=""
QUEUE=""
PASTE_URL=""
JOB=""

usage() { awk 'NR > 1 { if ($0 !~ /^#/) exit; sub(/^# ?/, ""); print }' "$0"; exit 0; }

need_arg() { [ "$1" -ge 2 ] || { echo "$2 needs an argument (see -h)" >&2; exit 1; }; }

while [ $# -gt 0 ]; do
    case "$1" in
        -f) need_arg $# -f; LOGS+=("$2"); shift 2 ;;
        -c) ASKED=1; shift ;;
        -s) COMPLETE=0; shift ;;
        -g) need_arg $# -g; GPU_OVERRIDE="$2"; shift 2 ;;
        -p) need_arg $# -p; POSTPROC="$2"; shift 2 ;;
        -q) need_arg $# -q; QUEUE="$2"; shift 2 ;;
        -u) need_arg $# -u; PASTE_URL="$2"; shift 2 ;;
        -n) NO_PASTE=1; shift ;;
        -r) REPLACE=1; shift ;;
        -t) TEST_KEY=1; shift ;;
        -h|--help) usage ;;
        -*) echo "unknown option: $1" >&2; exit 1 ;;
        *)  JOB="$1"; shift ;;
    esac
done
if [ "$ASKED" -eq 1 ] && [ "$COMPLETE" -eq 0 ]; then
    echo "-c marks the job COMPLETED and -s leaves it alone; give one of them" >&2
    exit 1
fi
if [ "$NO_PASTE" -eq 1 ] || [ -n "$PASTE_URL" ]; then
    if [ "$ASKED" -eq 1 ]; then
        echo "-c needs the log linked through the API, so not with -n or -u" >&2
        exit 1
    fi
    COMPLETE=0
    [ -n "$PASTE_URL" ] &&
        echo "note: with -u the log is not linked through the API, so the job's status" \
             "is left alone" >&2
fi

# ---- job name -------------------------------------------------------------
if [ -z "$JOB" ]; then
    if [ -r jobname.txt ]; then
        JOB=$(tr -d ' \t\n\r' < jobname.txt)
    else
        JOB=$(basename "$PWD")
        echo "note: no jobname.txt and no name given, using '$JOB'" >&2
    fi
fi

if [ "$TEST_KEY" -eq 1 ]; then
    nfsq_load_key || exit 1
    echo "key file: $NFSQ_KEY_FILE"
    nfsq_find "$JOB" "$QUEUE" || exit 1
    echo "$JOB: queue $NFSQ_QUEUE, status ${N_status:-?} (${N_status_name:-?})"
    echo "postprocessor: ${N_postprocessor:-<none>}"
    if [ -n "${N_pastebin:-}" ]; then
        echo "pastebin: $(nfsq_paste_url "$N_pastebin")"
    else
        echo "pastebin: <none>"
    fi
    exit 0
fi

[ ${#LOGS[@]} -eq 0 ] && LOGS=(msieve.log)
for f in "${LOGS[@]}"; do
    [ -r "$f" ] || { echo "cannot read $f" >&2; exit 1; }
done

# ---- assemble the log we parse and paste ----------------------------------
LOG=$(mktemp); trap 'rm -f "$LOG"' EXIT
cat "${LOGS[@]}" > "$LOG"

# ---- parse ----------------------------------------------------------------
# The log accumulates every msieve invocation, so anchor on the LAST linear
# algebra run that actually iterated (a bare all_matbuild=1 run also emits a
# BLanczosTime, and multi-density runs emit several "matrix is" lines).
eval "$(awk '
    function num(s) { gsub(/[^0-9]/, "", s); return s+0 }
    # first number in s, decimal point kept ("to 100.0" -> 100)
    function fnum(s) { match(s, /[0-9]+(\.[0-9]+)?/); return substr(s, RSTART, RLENGTH) + 0 }

    /commencing linear algebra/          { la = NR }
    /commencing Lanczos iteration/       { la_final = la }

    # relation counts (first occurrence: the filtering run)
    /hash collisions in .* relations/ && !total {
        for (i = 1; i <= NF; i++) if ($i == "in") total = num($(i+1))
    }
    /duplicates and .* unique relations/ && !uniq {
        for (i = 1; i <= NF; i++) if ($i == "and") uniq = num($(i+1))
    }

    { line[NR] = $0 }
    END {
        n = NR
        start = (la_final ? la_final : (la ? la : 1))
        # matrix / gpu / lanczos time: first match after the final LA start
        for (i = start; i <= n; i++) {
            s = line[i]
            if (!rows && s ~ /matrix is [0-9]+ x [0-9]+/) {
                match(s, /matrix is [0-9]+/); rows = num(substr(s, RSTART, RLENGTH))
            }
            if (!gpu && s ~ /using GPU [0-9]+ \(/) {
                gpu = substr(s, index(s, "(") + 1); sub(/\).*$/, "", gpu)
            }
            if (!dens && s ~ /selecting density [0-9]+/) {       # select_density=N
                match(s, /density [0-9]+/); dens = fnum(substr(s, RSTART, RLENGTH))
            }
            if (s ~ /BLanczosTime: [0-9]+/) { match(s, /: [0-9]+/); lt = num(substr(s, RSTART, RLENGTH)) }
        }

        # No select_density line.  If this was a multi-density build, identify the
        # density by the matrix that all_matbuild=1 logged with our row count:
        #   "building matrix for density N" ... "matrix is <rows> x ..."
        if (!dens && rows) {
            for (i = 1; i <= n; i++) {
                if (line[i] ~ /building matrix for density [0-9]+/) {
                    match(line[i], /density [0-9]+/); d = fnum(substr(line[i], RSTART, RLENGTH))
                } else if (d && line[i] ~ /matrix is [0-9]+ x [0-9]+/) {
                    match(line[i], /matrix is [0-9]+/)
                    if (num(substr(line[i], RSTART, RLENGTH)) == rows) { dens = d; break }
                }
            }
        }
        # Ordinary single-density job: filtering logs it, before the LA run.
        if (!dens) {
            for (i = start; i >= 1; i--)
                if (line[i] ~ /target matrix density (to )?[0-9.]+/) {
                    match(line[i], /density (to )?[0-9.]+/); dens = fnum(substr(line[i], RSTART, RLENGTH)); break
                }
            if (!dens) {
                for (i = n; i > start; i--)
                    if (line[i] ~ /target matrix density (to )?[0-9.]+/) {
                        match(line[i], /density (to )?[0-9.]+/); dens = fnum(substr(line[i], RSTART, RLENGTH)); break
                    }
            }
        }
        # Last resort: the highest density the merge attempted, which is not
        # necessarily the one the matrix was built at -- flag it as a guess.
        # Older builds log "trying target density N" per density; since the
        # shared multi-density merge, "writing cycles for target density N".
        if (!dens) {
            for (i = start; i >= 1; i--)
                if (line[i] ~ /(trying|cycles for) target density [0-9.]+/) {
                    match(line[i], /density [0-9.]+/); dens = fnum(substr(line[i], RSTART, RLENGTH))
                    guess = 1; break
                }
            if (!dens) {
                for (i = n; i > start; i--)
                    if (line[i] ~ /(trying|cycles for) target density [0-9.]+/) {
                        match(line[i], /density [0-9.]+/); dens = fnum(substr(line[i], RSTART, RLENGTH))
                        guess = 1; break
                    }
            }
        }
        # Default single-density runs on older builds never logged target_density;
        # fall back to the achieved average cycle weight from finish_cycles()
        # and flag it as derived so the operator can verify it.
        if (!dens) {
            for (i = start; i >= 1; i--)
                if (line[i] ~ /weight of [0-9]+ cycles is about [0-9]+ \([0-9.]+\/cycle\)/) {
                    match(line[i], /\([0-9.]+\/cycle\)/); dens = fnum(substr(line[i], RSTART, RLENGTH))
                    derived = 1; break
                }
            if (!dens) {
                for (i = n; i > start; i--)
                    if (line[i] ~ /weight of [0-9]+ cycles is about [0-9]+ \([0-9.]+\/cycle\)/) {
                        match(line[i], /\([0-9.]+\/cycle\)/); dens = fnum(substr(line[i], RSTART, RLENGTH))
                        derived = 1; break
                    }
            }
        }
        # A target the merge could not reach got the densest cycles it could
        # make (since 2026-12-02): "target density N is out of reach: ...
        # stopping at density D" holds for N and every target above it.  It
        # counts from the filtering run that wrote the cycles the LA used:
        # the last one before it to write this density ("writing cycles for
        # target density N", or "trying target density N" on the large-dataset
        # path, which merges each density on its own), else just the last one.
        # An attempt followed by "matrix not dense enough, retrying" was
        # thrown away, and its stop with it.
        if (dens) {
            sel = dens; w = 0
            for (i = start; i >= 1; i--)
                if (line[i] ~ ("(writing cycles for|trying) target density " sel "$")) { w = i; break }
            for (fr = (w ? w : start); fr >= 1; fr--)
                if (line[fr] ~ /commencing relation filtering/) break
            if (fr >= 1) {
                for (to = fr + 1; to < start && line[to] !~ /commencing relation filtering/; to++) ;
                for (i = fr; i < to; i++)
                    if (line[i] ~ ("trying target density " sel "$")) break
                if (i < to) {
                    fr = i
                    for (i = fr + 1; i < to && line[i] !~ /trying target density/; i++) ;
                    to = i
                }
                best = -1; pend = 0
                for (i = fr; i <= to; i++) {
                    s = (i < to ? line[i] : "")
                    if (i == to || s ~ /commencing full merge/) {
                        if (pend && pt <= sel && pt >= best) { best = pt; bd = pd }
                        pend = 0
                    }
                    if (s ~ /matrix not dense enough, retrying/) pend = 0
                    if (s ~ /target density [0-9.]+ is out of reach: .* stopping at density [0-9.]+/) {
                        match(s, /target density [0-9.]+/); pt = fnum(substr(s, RSTART, RLENGTH))
                        match(s, /stopping at density [0-9.]+/); pd = fnum(substr(s, RSTART, RLENGTH))
                        pend = 1
                    }
                }
                if (best >= 0) dens = bd
            }
        }

        # factors: the trailing block.  "c" = composite cofactor (driver.c), i.e.
        # the number is NOT fully factored -- keep the line and say so.
        f = ""
        for (i = n; i >= 1; i--) {
            if (line[i] ~ / (p|c|prp)[0-9]+ factor: [0-9]+/) {
                s = line[i]; sub(/^.*  /, "", s)
                if (s ~ /^c[0-9]+ /) composite = 1
                f = (f == "" ? s : s "\n" f)
            } else if (f != "") break
        }
        gsub(/\n/, "\\n", f); gsub(/"/, "", f)

        printf "TOTAL=%d\nUNIQ=%d\nROWS=%d\nDENS=%d\nLANTIME=%d\nGPU=\"%s\"\nFACTORS=\"%s\"\nDENS_GUESS=%d\nDENS_DERIVED=%d\nCOMPOSITE=%d\n",
               total, uniq, rows, dens, lt, gpu, f, guess, derived, composite
    }
' "$LOG")"

# ---- format ---------------------------------------------------------------
fmt_m()  { awk -v n="$1" 'BEGIN { printf "%.0fM", n/1e6 }'; }
fmt_mat(){ awk -v n="$1" 'BEGIN { printf "%.1fM", n/1e6 }'; }
fmt_hm() { awk -v s="$1" 'BEGIN { h=int(s/3600); m=int((s%3600)/60)
                                  if (h) printf "%dh%02dm", h, m; else printf "%dm", m }'; }

# "NVIDIA GeForce RTX 5070" -> "5070";  "Tesla V100-SXM2-16GB" -> "V100"
short_gpu() {
    local g="$1"
    g=${g#NVIDIA }; g=${g#GeForce }; g=${g#Tesla }; g=${g#RTX }; g=${g#GTX }
    g=${g%%-*}
    echo "$g"
}
[ -n "$GPU_OVERRIDE" ] && GPU="$GPU_OVERRIDE" || GPU=$(short_gpu "$GPU")

warn=0
for v in TOTAL UNIQ ROWS DENS LANTIME; do
    [ "${!v}" -eq 0 ] 2>/dev/null && { echo "warning: could not parse $v from the log" >&2; warn=1; }
done
[ -z "$GPU" ] && { echo "warning: no 'using GPU' line in the log (CPU or MPI run?) -- use -g" >&2; warn=1; }
[ -z "$FACTORS" ] && { echo "warning: no factors found -- did -nc3 finish?" >&2; warn=1; }
[ "$DENS_GUESS" -eq 1 ] && { echo "warning: TD=$DENS is the last density tried, not necessarily the one used" >&2; warn=1; }
[ "$DENS_DERIVED" -eq 1 ] && { echo "warning: TD=$DENS was inferred from achieved cycle weight (no target_density line in log)" >&2; warn=1; }
[ "$COMPOSITE" -eq 1 ] && { echo "warning: a composite (c) cofactor is in the output -- NOT fully factored" >&2; warn=1; }

# ---- pastebin -------------------------------------------------------------
# Sets PASTE_URL, and JOB_POSTPROC for -c.  Messages go to stderr.
JOB_POSTPROC="" JOB_STATUS=""
upload() {
    nfsq_load_key || return 1
    nfsq_find "$JOB" "$QUEUE" || return 1
    JOB_POSTPROC=${N_postprocessor:-} JOB_STATUS=${N_status:-}
    if [ -n "${N_pastebin:-}" ] && [ "$REPLACE" -eq 0 ]; then
        PASTE_URL=$(nfsq_paste_url "$N_pastebin")
        echo "note: $JOB already has a log ($PASTE_URL), so nothing was uploaded;" \
             "-r uploads this one and points $JOB at it instead" >&2
        return 0
    fi
    local size reply code
    size=$(stat -c %s "$LOG")
    if [ "$size" -gt $((8 * 1024 * 1024)) ]; then
        echo "the log is $size bytes, over the pastebin's 8 MB limit" >&2
        return 1
    fi
    reply=$(mktemp)
    code=$(nfsq_curl "$reply" -s --max-time 300 \
             --form-string action=pastebin --form-string "queue=$NFSQ_QUEUE" \
             --form-string "name=$JOB" \
             -F "text=@$LOG;type=text/plain;filename=msieve.log" "$NFSQ_URL")
    nfsq_parse "$reply"
    rm -f "$reply"
    if [ "$code" != 200 ] && [ "$code" != 201 ] || [ "${J_ok:-}" != 1 ] ||
       [ -z "${J_url:-}" ]; then
        echo "pastebin upload failed: $(nfsq_why "$code")" >&2
        return 1
    fi
    # the status pages link pastebin/KEY next to the API
    case "$J_url" in
        https://*) ;;
        *) J_url="${NFSQ_URL%/*}/pastebin/${J_key:-}" ;;
    esac
    echo "uploaded ${J_bytes:-?} bytes as $J_url; $JOB's pastebin field was" \
         "${J_previous_pastebin:-empty}" >&2
    PASTE_URL=$J_url
}

# ---- mark the job completed (unless -s) --------------------------------------
complete() {
    # a postprocessor set by hand is kept
    if [ "$JOB_STATUS" = 4 ]; then
        echo "$JOB is already COMPLETED, postprocessor \"$JOB_POSTPROC\"; left as it is" >&2
        return 0
    fi
    if [ -z "$FACTORS" ] || [ "$COMPOSITE" -eq 1 ]; then
        echo "not marking $JOB completed: the log does not show it fully factored" >&2
        return 1
    fi
    local who=${POSTPROC:-${JOB_POSTPROC%%:*}} sizes pp reply code
    who=${who%"${who##*[![:space:]]}"}
    if [ -z "$who" ]; then
        echo "not marking $JOB completed: it has no postprocessor; give your name with -p" >&2
        return 1
    fi
    # p58 * p67 * p108; probable primes (prp58) are written p58 too
    sizes=$(printf '%b\n' "$FACTORS" |
            awk 'NF { t = $1; sub(/^prp/, "p", t); printf "%s%s", (n++ ? " * " : ""), t }')
    pp="$who: $sizes"
    reply=$(mktemp)
    code=$(nfsq_curl "$reply" -s --max-time 60 \
             --form-string action=update --form-string "queue=$NFSQ_QUEUE" \
             --form-string "name=$JOB" --form-string status=4 \
             --form-string "postprocessor=$pp" "$NFSQ_URL")
    nfsq_parse "$reply"
    rm -f "$reply"
    if [ "$code" != 200 ] && [ "$code" != 201 ] || [ "${J_ok:-}" != 1 ]; then
        echo "marking $JOB completed failed: $(nfsq_why "$code")" >&2
        return 1
    fi
    echo "$JOB is now ${N_status_name:-COMPLETED}, postprocessor" \
         "\"${N_postprocessor:-$pp}\"" >&2
}

if [ -z "$PASTE_URL" ] && [ "$NO_PASTE" -eq 0 ]; then
    if ! upload; then
        PASTE_URL="<paste failed -- upload msieve.log manually>"
        [ "$COMPLETE" -eq 1 ] && echo "not marking $JOB completed: its log is not linked" >&2
        warn=1
    elif [ "$COMPLETE" -eq 1 ]; then
        complete || warn=1
    fi
fi

# ---- emit -----------------------------------------------------------------
POST=$(cat <<EOF
$JOB is complete at $(fmt_m "$TOTAL") ($(fmt_m "$UNIQ") unique) relations. Lanczos was $(fmt_hm "$LANTIME") on a $(fmt_mat "$ROWS") matrix on a $GPU at TD=$DENS.

[CODE]$(printf '%b' "$FACTORS")[/CODE]
EOF
)
[ -n "$PASTE_URL" ] && POST=$(printf '%s\n\n%s' "$POST" "$PASTE_URL")

printf '%s\n' "$POST"
if command -v clip.exe >/dev/null 2>&1; then
    printf '%s\n' "$POST" | clip.exe && echo >&2 && echo "(copied to Windows clipboard)" >&2
fi
exit $warn
