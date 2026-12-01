#!/usr/bin/env bash
#
# download.sh -- download an NFS@Home number's relations, factor base and
#                ini file through the queue API, for setup_job.sh.
#
# Usage:  ./download.sh [-q QUEUE] NAME
#
#   NAME       the number's name in the queue, e.g. C188_660_1201
#   -q QUEUE   its queue: 14e, 15e, 15e_small, 16e, 16e_small or cuda
#              (default: look for NAME in all of them)
#   -h         help
#
# Writes NAME.fb, NAME.ini and NAME.dat.gz to the current directory, and
# checks their sizes against the server's.  The relations go to
# NAME.dat.gz.part until they are complete.  Run it again after an
# interruption: it resumes from the .part file if the server allows that, and
# otherwise starts over (the API did not resume as of 2026-12-01; the
# relations came at ~5 MB/s, about an hour per 20 GB).  The API key goes in
# ~/.config/nfsq/key, mode 600 (see nfs_api.sh).

set -euo pipefail

source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/nfs_api.sh" || exit 1

usage() { awk 'NR > 1 { if ($0 !~ /^#/) exit; sub(/^# ?/, ""); print }' "$0"; exit "${1:-0}"; }

QUEUE=""
while getopts q:h opt; do
    case $opt in
        q) QUEUE=$OPTARG ;;
        h) usage ;;
        *) usage 1 >&2 ;;
    esac
done
shift $((OPTIND - 1))
[ $# -eq 1 ] || usage 1 >&2
NAME=$1
[[ $NAME =~ ^[A-Za-z0-9._-]+$ ]] || { echo "bad name: $NAME" >&2; exit 1; }

nfsq_load_key
nfsq_find "$NAME" "$QUEUE"
echo "$NAME: queue $NFSQ_QUEUE, status ${N_status:-?} (${N_status_name:-?})${N_postprocessor:+, postprocessor $N_postprocessor}"
case "${N_status:-}" in
    0|1) echo "note: $NAME's status is ${N_status_name:-?}, so its relations may still grow" >&2 ;;
esac

human() {
    awk -v b="$1" 'BEGIN { if (b >= 1e9) printf "%.1f GB", b / 1e9
                           else if (b >= 1e6) printf "%.1f MB", b / 1e6
                           else printf "%d bytes", b }'
}

# fetch TYPE: download NAME.TYPE through NAME.TYPE.part
fetch() {
    local type=$1 dest=$NAME.$1 part=$NAME.$1.part
    local var=F_${1//./_} expect have=0 code rc progress=(-s)
    expect=${!var:-}
    if [ -z "$expect" ]; then
        echo "the server has no $dest yet (it appears once sieving results are processed)" >&2
        return 1
    fi
    if [ -e "$dest" ]; then
        have=$(stat -c %s "$dest")
        [ "$have" = "$expect" ] && { echo "$dest: already here"; return 0; }
        echo "$dest is already here with $have bytes, but the server's has $expect; move it away first" >&2
        return 1
    fi
    if [ -e "$part" ]; then
        have=$(stat -c %s "$part")
        if [ "$have" -gt "$expect" ]; then
            echo "$part is bigger than the server's file; starting over" >&2
            rm -f "$part"
            have=0
        fi
    fi
    # curl's meter shows bytes and speed (the API sends no total for a bar)
    [ "$type" = dat.gz ] && [ -t 2 ] && progress=()

    while [ "$have" -lt "$expect" ]; do
        if [ "$have" -gt 0 ]; then
            echo "resuming $dest at $(human "$have") of $(human "$expect")"
        else
            echo "downloading $dest ($(human "$expect"))"
        fi
        # ${a[@]+...}: an empty array is "unbound" under set -u before bash 4.4
        code=$(nfsq_curl "$part" --fail -C - ${progress[@]+"${progress[@]}"} -G \
                 --data-urlencode action=download --data-urlencode "queue=$NFSQ_QUEUE" \
                 --data-urlencode "name=$NAME" --data-urlencode "file=$type" \
                 "$NFSQ_URL") && rc=0 || rc=$?
        if [ "$rc" -eq 33 ]; then
            # the server ignored the range request
            echo "the server cannot resume downloads; starting $dest over" >&2
            rm -f "$part"
            have=0
            continue
        fi
        if [ "$rc" -ne 0 ]; then
            case "$code" in
                401) echo "downloading $dest: the server refused the API key" >&2 ;;
                404) echo "downloading $dest: the server has no such file" >&2 ;;
                000) echo "downloading $dest: no reply (curl exit $rc)" >&2 ;;
                *)   echo "downloading $dest: HTTP $code, curl exit $rc" >&2 ;;
            esac
            [ -s "$part" ] && echo "run again to continue from $part (or start over, if the server cannot resume)" >&2
            return 1
        fi
        have=$(stat -c %s "$part")
        if [ "$have" -lt "$expect" ]; then
            echo "$dest stopped at $have of $expect bytes; run again to continue (or start over, if the server cannot resume)" >&2
            return 1
        fi
    done
    if [ "$have" -gt "$expect" ]; then
        echo "note: $dest grew from $expect to $have bytes since the lookup (still sieving?)" >&2
    fi
    mv "$part" "$dest"
}

# the small files first, so a missing one shows up before the long download
for type in fb ini dat.gz; do
    fetch "$type"
done
echo "Done; ./setup_job.sh sets up the job from these files."
