#!/usr/bin/env bash
#
# download.sh -- download an NFS@Home number's relations, factor base and
#                ini file through the queue API, for setup_job.sh.
#
# Usage:  ./download.sh [-q QUEUE] [-u] NAME
#
#   NAME       the number's name in the queue, e.g. C188_660_1201
#   -q QUEUE   its queue: 14e, 15e, 15e_small, 16e, 16e_small or cuda
#              (default: look for NAME in all of them)
#   -u         update: NAME.dat.gz here is an earlier copy (setup_job.sh keeps
#              it); fetch only the relations added to the server's since, and
#              append them to msieve.dat if setup_job.sh made it from that copy
#   -h         help
#
# Writes NAME.fb, NAME.ini and NAME.dat.gz to the current directory, and
# checks their sizes against the server's.  The relations go to
# NAME.dat.gz.part until they are complete, at ~5 MB/s (about an hour per
# 20 GB).  If the connection closes partway, it resumes from where it stopped,
# as long as each try gets further (before the server sent files with
# X-Sendfile, late on 2026-12-01, it closed every download after 2-3
# minutes).  Run it again after an interruption: it resumes from the .part
# file, or starts over if the server cannot resume.  A download that ends
# partway through a gzip member (the server was adding one as it was sent)
# stays NAME.dat.gz.part, and running again fetches the rest.  The API key
# goes in ~/.config/nfsq/key, mode 600 (see nfs_api.sh).
#
# The server's relations file only grows at its end, a gzip member at a time,
# so -u first checks that the server's file has the copy's last 4 KiB and
# starts a gzip member where the copy ends.  The new bytes go to
# NAME.dat.gz.tail-SIZE, SIZE being the copy's (a sparse file, with nothing
# before that), and are appended to the copy only once they decompress, so an
# interruption never costs the copy; running again resumes the tail.
# msieve.dat.from (written by setup_job.sh) says how much of NAME.dat.gz
# msieve.dat holds.  -u leaves msieve.dat alone while an msieve runs in this
# directory or anything has msieve.dat open; run it again after.

set -euo pipefail

source "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/nfs_api.sh" || exit 1

usage() { awk 'NR > 1 { if ($0 !~ /^#/) exit; sub(/^# ?/, ""); print }' "$0"; exit "${1:-0}"; }

QUEUE="" UPDATE=0
while getopts q:uh opt; do
    case $opt in
        q) QUEUE=$OPTARG ;;
        u) UPDATE=1 ;;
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

# ends_whole FILE: whether FILE ends where a gzip member ends: one of the
# last gzip headers in its last 16 MiB starts members that decompress right
# to the end.  With no header there to try, it cannot tell, and says yes.
ends_whole() {
    python3 -I -c '
import os, sys, zlib
path = sys.argv[1]
size = os.path.getsize(path)
with open(path, "rb") as f:
    f.seek(max(0, size - (16 << 20)))
    buf = f.read()

def runs_to_end(data):
    pos = 0
    while pos < len(data):
        d = zlib.decompressobj(31)
        try:
            while not d.eof and pos < len(data):
                d.decompress(data[pos:pos + 65536])
                pos += 65536
        except zlib.error:
            return False
        if not d.eof:
            return False
        pos = min(pos, len(data)) - len(d.unused_data)
    return True

end, tried = len(buf), 0
while tried < 8:
    end = buf.rfind(b"\x1f\x8b\x08", 0, end)
    if end < 0:
        break
    if runs_to_end(buf[end:]):
        sys.exit(0)
    tried += 1
sys.exit(1 if tried else 0)
' "$1"
}

# fetch TYPE [SKIP]: download NAME.TYPE through NAME.TYPE.part.  With SKIP
# (-u), only the bytes past the first SKIP: they go to NAME.TYPE.tail-SKIP, a
# sparse file whose first SKIP bytes are a hole (so curl resumes there), left
# for append_tail to check and add.  A .part or tail is only ever thrown away
# when the server cannot resume, to download it whole again.
fetch() {
    local type=$1 skip=${2:-0} dest=$NAME.$1 part=$NAME.$1.part
    local var=F_${1//./_} expect have=0 before code rc=0 progress=(-s) retry="" noresume=0
    expect=${!var:-}
    if [ -z "$expect" ]; then
        echo "the server has no $dest yet (it appears once sieving results are processed)" >&2
        return 1
    fi
    if [ "$skip" -gt 0 ]; then
        part=$dest.tail-$skip
        [ -e "$part" ] || truncate -s "$skip" "$part"
    elif [ -e "$dest" ]; then
        have=$(stat -c %s "$dest")
        [ "$have" = "$expect" ] && { echo "$dest: already here"; return 0; }
        local hint="move it away first"
        [ "$type" = dat.gz ] && [ "$have" -lt "$expect" ] &&
            hint="-u fetches only what was added, or move it away first"
        echo "$dest is already here with $have bytes, but the server's has $expect; $hint" >&2
        return 1
    fi
    if [ -e "$part" ]; then
        have=$(stat -c %s "$part")
        if [ "$have" -gt "$expect" ]; then
            # the lookup can lag what an earlier run fetched: an hour's
            # download is not thrown away over that
            echo "$part has $have bytes, more than the $expect the server gave for $dest;" \
                 "run again later (or delete it, if the server's file was replaced)" >&2
            return 1
        fi
    fi
    # curl's meter for the long one, on a terminal
    [ "$type" = dat.gz ] && [ -t 2 ] && progress=()

    while [ "$have" -lt "$expect" ]; do
        if [ -n "$retry" ]; then
            echo "$retry at $(human "$have") of $(human "$expect"); resuming"
        elif [ "$have" -gt "$skip" ]; then
            echo "resuming $dest at $(human "$have") of $(human "$expect")"
        elif [ "$skip" -gt 0 ]; then
            echo "downloading the $(human $((expect - skip))) added to $dest"
        else
            echo "downloading $dest ($(human "$expect"))"
        fi
        retry="" before=$have
        # ${a[@]+...}: an empty array is "unbound" under set -u before bash 4.4
        code=$(nfsq_curl "$part" --fail -C - ${progress[@]+"${progress[@]}"} -G \
                 --data-urlencode action=download --data-urlencode "queue=$NFSQ_QUEUE" \
                 --data-urlencode "name=$NAME" --data-urlencode "file=$type" \
                 "$NFSQ_URL") && rc=0 || rc=$?
        if [ "$rc" -eq 33 ]; then
            # the server ignored the range request
            rm -f "$part"
            if [ "$skip" -gt 0 ]; then
                echo "the server cannot resume downloads, which -u needs; $dest is unchanged" >&2
                return 1
            fi
            echo "the server cannot resume downloads; starting $dest over" >&2
            have=0 noresume=1
            continue
        fi
        have=$(stat -c %s "$part" 2> /dev/null || echo 0)
        [ "$have" -ge "$expect" ] && break
        case $rc in
            # The connection closed partway (the server did this to every
            # download after 2-3 minutes before it used X-Sendfile); go on
            # from where it stopped, as long as each try gets further.
            0|16|18|56|92)
                if [ "$have" -gt "$before" ]; then
                    if [ "$noresume" = 0 ]; then
                        retry="the connection closed"
                        continue
                    fi
                    echo "$dest: the connection closed at $(human "$have") of $(human "$expect")," \
                         "and the server cannot resume downloads; try again later" >&2
                    return 1
                fi ;;
        esac
        if [ "$rc" -eq 0 ]; then
            echo "$dest stopped at $have of $expect bytes; run again to continue (or start over, if the server cannot resume)" >&2
            return 1
        fi
        case "$code" in
            401) echo "downloading $dest: the server refused the API key" >&2 ;;
            404) echo "downloading $dest: the server has no such file" >&2 ;;
            000) echo "downloading $dest: no reply (curl exit $rc)" >&2 ;;
            '')  echo "downloading $dest: curl stopped (exit $rc)" >&2 ;;
            *)   echo "downloading $dest: HTTP $code, curl exit $rc" >&2 ;;
        esac
        [ "$have" -gt "$skip" ] && echo "run again to continue from $part (or start over, if the server cannot resume)" >&2
        return 1
    done
    if [ "$have" -gt "$expect" ]; then
        if [ "$rc" -ne 0 ]; then
            # what came after the lookup's size may stop partway through a
            # piece the server was appending
            echo "note: $dest grew past the $expect bytes the server gave, and the" \
                 "connection closed; keeping the first $expect" >&2
            truncate -s "$expect" "$part"
        else
            echo "note: $dest grew from $expect to $have bytes since the lookup (still sieving?)" >&2
        fi
    fi
    if [ "$skip" -gt 0 ]; then
        return 0
    fi
    if [ "$type" = dat.gz ] && ! ends_whole "$part"; then
        echo "$part ends partway through a gzip member (the server was adding it as this was" \
             "sent); run again in a minute or two to fetch the rest" >&2
        return 1
    fi
    mv "$part" "$dest"
}

DAT=$NAME.dat.gz

# continues FILE: whether the server's dat.gz goes on where FILE ends: the
# same last 4 KiB, then the start of a gzip member
continues() {
    local file=$1 end lo tmp code rc=0 magic got
    end=$(stat -c %s "$file")
    lo=$(( end > 4096 ? end - 4096 : 0 ))
    tmp=$(mktemp) || return 1
    code=$(nfsq_curl "$tmp" -s --max-time 60 -r "$lo-$((end + 2))" -G \
             --data-urlencode action=download --data-urlencode "queue=$NFSQ_QUEUE" \
             --data-urlencode "name=$NAME" --data-urlencode file=dat.gz "$NFSQ_URL") || rc=$?
    if [ "$rc" -ne 0 ] || [ "$code" != 206 ]; then
        rm -f "$tmp"
        case "$rc:$code" in
            0:200) echo "the server sent all of its $DAT, not just the end -u asked for, so -u" \
                        "cannot work; move $file away to download it whole" >&2 ;;
            0:416) echo "the server's $DAT is now shorter than this copy; move $file away to" \
                        "download it whole" >&2 ;;
            0:401) echo "checking the end of the server's $DAT: the server refused the API key" >&2 ;;
            0:*)   echo "checking the end of the server's $DAT got HTTP $code; run again later" >&2 ;;
            *)     echo "could not check the end of the server's $DAT (curl exit $rc); run again" \
                        "later" >&2 ;;
        esac
        return 1
    fi
    got=$(( $(stat -c %s "$tmp") - (end - lo) ))
    magic=$(tail -c +$((end - lo + 1)) "$tmp" | head -c 3 | od -An -tx1 | tr -d ' \n')
    if ! cmp -s <(head -c $((end - lo)) "$tmp") <(tail -c +$((lo + 1)) "$file"); then
        rm -f "$tmp"
        echo "the server's $DAT is not this copy plus new gzip members; move $file away" \
             "to download it whole" >&2
        return 1
    fi
    rm -f "$tmp"
    if [ "$got" -lt 3 ]; then
        echo "the server's $DAT has only $got bytes past this copy so far (it is being added" \
             "to); run again in a minute or two" >&2
        return 1
    fi
    if [ "$magic" != 1f8b08 ]; then
        echo "the server's $DAT is not this copy plus new gzip members; move $file away" \
             "to download it whole" >&2
        return 1
    fi
}

# append_tail SKIP: append the bytes past SKIP in $DAT.tail-SKIP to $DAT, once
# they decompress right to their end
append_tail() {
    local skip=$1 file=$DAT.tail-$1 size unzip=gzip
    command -v pigz > /dev/null && unzip=pigz
    size=$(stat -c %s "$file")
    if ! tail -c +$((skip + 1)) "$file" | "$unzip" -dc > /dev/null 2>&1; then
        echo "the $(human $((size - skip))) added to the server's $DAT do not decompress to their" \
             "end (it was adding to them as they were sent); run ./download.sh -u $NAME again in" \
             "a minute or two to fetch the rest" >&2
        return 1
    fi
    if ! tail -c +$((skip + 1)) "$file" >> "$DAT"; then
        if truncate -s "$skip" "$DAT"; then
            echo "appending to $DAT failed (disk full?); it is back as it was" >&2
        else
            echo "appending to $DAT failed, and cutting it back to its $skip bytes did too;" \
                 "do that by hand (truncate -s $skip $DAT)" >&2
        fi
        return 1
    fi
    rm -f "$file"
}

# msieve_here: who is using msieve.dat here, if anyone: an msieve (any
# executable named msieve*) running in this directory, or anything with
# msieve.dat open
msieve_here() {
    local here pid fd pat
    here=$(pwd -P)
    for pid in $(pgrep '^msieve' || true); do
        if [ "$(readlink "/proc/$pid/cwd" 2> /dev/null)" = "$here" ]; then
            echo "$(cat "/proc/$pid/comm" 2> /dev/null) (pid $pid) is running here"
            return 0
        fi
    done
    pat=$(printf '%s' "$here/msieve.dat" | sed 's/[][*?\\]/\\&/g')
    fd=$(find /proc/[0-9]*/fd -maxdepth 1 -lname "$pat" 2> /dev/null | head -n 1 || true)
    if [ -n "$fd" ]; then
        pid=${fd#/proc/}
        pid=${pid%%/*}
        echo "$(cat "/proc/$pid/comm" 2> /dev/null) (pid $pid) has msieve.dat open"
        return 0
    fi
    return 1
}

# add_relations: append the relations $DAT gained since msieve.dat was made
# from it to msieve.dat
add_relations() {
    local src="" from="" rest="" end n who size
    local later="run ./download.sh -u $NAME again after it stops, to add the new relations to msieve.dat"
    if [ ! -e msieve.dat ]; then
        echo "no msieve.dat here; ./setup_job.sh makes it from $DAT"
        return 0
    fi
    if [ ! -e msieve.dat.from ]; then
        echo "msieve.dat.from is missing (setup_job.sh writes it since 2026-12-02), so it is" \
             "unknown which relations msieve.dat holds; not changing msieve.dat" >&2
        return 1
    fi
    read -r src from rest < msieve.dat.from || true
    if [ -z "$src" ] || ! [[ $from =~ ^[0-9]+$ ]] || [ -n "$rest" ]; then
        echo "msieve.dat.from should be \"<.gz file> <bytes of it in msieve.dat>\", not" \
             "\"$(head -c 200 msieve.dat.from | tr '\n' ' ')\"; not changing msieve.dat" >&2
        return 1
    fi
    if [ "$src" != "$DAT" ]; then
        echo "msieve.dat is from $src, not $DAT; not changing it" >&2
        return 1
    fi
    end=$(stat -c %s "$DAT")
    if [ "$from" -gt "$end" ]; then
        echo "msieve.dat.from says msieve.dat holds $from bytes of $DAT, but it has only $end;" \
             "not changing msieve.dat" >&2
        return 1
    fi
    if [ "$from" -eq "$end" ]; then
        echo "msieve.dat already has every relation in $DAT"
        return 0
    fi
    if who=$(msieve_here); then
        echo "$who; $later" >&2
        return 1
    fi
    # decompress the new members whole before touching msieve.dat
    if ! tail -c +$((from + 1)) "$DAT" | gzip -dc > msieve.dat.new; then
        rm -f msieve.dat.new
        echo "$DAT past byte $from does not decompress; msieve.dat is unchanged" >&2
        return 1
    fi
    n=$(wc -l < msieve.dat.new)
    # that can take minutes, so look again
    if who=$(msieve_here); then
        rm -f msieve.dat.new
        echo "$who; $later" >&2
        return 1
    fi
    size=$(stat -c %s msieve.dat)
    if ! echo "$DAT $end" > msieve.dat.from.new || ! cat msieve.dat.new >> msieve.dat; then
        rm -f msieve.dat.new msieve.dat.from.new
        if truncate -s "$size" msieve.dat; then
            echo "appending to msieve.dat failed (disk full?); it is back as it was" >&2
        else
            echo "appending to msieve.dat failed, and cutting it back to its $size bytes did" \
                 "too; do that by hand (truncate -s $size msieve.dat)" >&2
        fi
        return 1
    fi
    mv msieve.dat.from.new msieve.dat.from
    rm -f msieve.dat.new
    echo "added $n relations to msieve.dat (from the last $(human $((end - from))) of $DAT)"
}

if [ "$UPDATE" = 1 ]; then
    if [ ! -e "$DAT" ]; then
        if [ -e "$DAT.part" ]; then
            echo "$DAT.part is an unfinished download; ./download.sh $NAME (without -u)" \
                 "finishes it" >&2
        else
            echo "no $DAT here to update (without -u, the whole file is downloaded)" >&2
        fi
        exit 1
    fi
    if [ -e "$DAT.part" ]; then
        echo "both $DAT and $DAT.part are here; move one away" >&2
        exit 1
    fi
    have=$(stat -c %s "$DAT")
    # a tail for another size of the copy is stale: appended already, or
    # left from a copy since replaced
    for f in "$DAT".tail-*; do
        if [ -e "$f" ] && [ "$f" != "$DAT.tail-$have" ]; then
            rm -f "$f"
        fi
    done
    if [ -z "${F_dat_gz:-}" ]; then
        echo "the server has no $DAT" >&2
        exit 1
    elif [ "$F_dat_gz" -lt "$have" ]; then
        echo "$DAT has $have bytes, more than the server's $F_dat_gz; not updating it" >&2
        exit 1
    elif [ "$F_dat_gz" -gt "$have" ]; then
        continues "$DAT" || exit 1
        echo "the server's $DAT has $(human $((F_dat_gz - have))) more than this copy"
        # setup_job.sh renamed the .fb and .ini, and they do not change
        fetch dat.gz "$have" || exit 1
        append_tail "$have" || exit 1
    else
        echo "$DAT: the server's has nothing more yet"
    fi
    add_relations || exit 1
    echo "Done."
else
    # the small files first, so a missing one shows up before the long download
    for type in fb ini dat.gz; do
        fetch "$type"
    done
    echo "Done; ./setup_job.sh sets up the job from these files."
fi
