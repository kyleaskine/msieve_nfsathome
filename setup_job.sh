#!/bin/bash
#
# setup_job.sh -- set up the current directory for msieve from an NFS@Home
# number's files (download.sh writes them): NAME.fb becomes msieve.fb, NAME.ini
# worktodo.ini, and NAME.dat.gz is decompressed into msieve.dat.  NAME goes to
# jobname.txt for report_job.sh.
#
# NAME.dat.gz stays, under its own name since msieve will not run with both
# msieve.dat and msieve.dat.gz, and msieve.dat.from records how much of it
# msieve.dat holds, so ./download.sh -u NAME can later fetch just the
# relations added since and append them.  Delete it when the job is done.
# Nothing is renamed until the relations have decompressed, so a failure
# leaves the directory as it was.

set -euo pipefail

# Ignore files a previous run already renamed, so a leftover msieve.fb can't be
# mistaken for the job's own .fb (which would put "msieve" in jobname.txt).
fbs=$(ls *.fb 2>/dev/null | grep -vx 'msieve\.fb' || true)
if [ -z "$fbs" ]; then
    echo "Error: no .fb file here"
    exit 1
fi
if [ "$(printf '%s\n' "$fbs" | wc -l)" -gt 1 ]; then
    echo "Error: more than one job's .fb is here:" $fbs
    exit 1
fi
fb=$fbs
jobname=${fb%.fb}

if [ -e "$jobname.dat.gz.part" ]; then
    echo "Error: $jobname.dat.gz.part is here, so its download has not finished" \
         "(./download.sh $jobname finishes it)"
    exit 1
fi

# only: the one file its arguments name, or nothing
only() { [ $# -eq 1 ] && printf '%s' "$1"; return 0; }

# NAME.dat.gz and NAME.ini, or else the only other .gz or .ini here.  Every
# job directory keeps its NAME.dat.gz now, so another .dat.gz is another
# job's and is never picked.
gz=$jobname.dat.gz
[ -e "$gz" ] || gz=$(only $(ls *.gz 2>/dev/null | grep -v '\.dat\.gz$' || true))
ini=$jobname.ini
[ -e "$ini" ] || ini=$(only $(ls *.ini 2>/dev/null | grep -vx 'worktodo\.ini' || true))

if [ -z "$gz" ] || [ -z "$ini" ]; then
    echo "Error: could not find all three required files (.gz, .fb, .ini) for $jobname"
    if [ -z "$gz" ]; then
        echo "  missing: $jobname.dat.gz"
        others=$(ls *.dat.gz 2>/dev/null | grep -vx 'msieve\.dat\.gz' || true)
        if [ -n "$others" ]; then
            echo "  (not using" $others "-- another job's; if it is this job's, rename it" \
                 "$jobname.dat.gz)"
        fi
    fi
    [ -z "$ini" ] && echo "  missing: $jobname.ini"
    exit 1
fi
if [ -e msieve.dat ] || [ -e msieve.dat.gz ]; then
    echo "Error: msieve.dat or msieve.dat.gz is already here (another job's?); move it away first"
    exit 1
fi

echo "Found: $gz, $fb, $ini"

# Only the bytes there now: ./download.sh -u may be appending to it.
size=$(stat -c %s "$gz")
echo "Decompressing $gz into msieve.dat (keeping $gz)..."
unzip=gzip
command -v pigz > /dev/null && unzip=pigz
if ! head -c "$size" "$gz" | "$unzip" -dc > msieve.dat.part; then
    rm -f msieve.dat.part
    echo "Error: $gz does not decompress (an unfinished or damaged download?); nothing was changed"
    exit 1
fi
mv msieve.dat.part msieve.dat
echo "$gz $size" > msieve.dat.from

# Remember the NFS@Home job name (e.g. C170_2664_1354) before we rename
# everything to msieve.*; report_job.sh reads it back out.
echo "$jobname" > jobname.txt
echo "Job name: $jobname (saved to jobname.txt)"

mv "$fb"  msieve.fb
mv "$ini" worktodo.ini

find . -name "*:Zone.Identifier" -delete
echo "Cleaned up Zone.Identifier files"

echo "Done."
