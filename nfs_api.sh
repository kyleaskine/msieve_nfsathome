# nfs_api.sh -- helpers for the NFS@Home queue API, sourced by download.sh
# and report_job.sh.  API reference:
#   https://escatter11.fullerton.edu/nfs/queue_api.md
#
# The key goes in ~/.config/nfsq/key, mode 600 (or the file $NFSQ_KEY_FILE
# names).  $NFSQ_URL replaces the API URL, for tests; it must be https.
# Needs curl and python3 (to read the JSON replies).

NFSQ_URL=${NFSQ_URL:-https://escatter11.fullerton.edu/nfs/queue_api.php}
NFSQ_KEY_FILE=${NFSQ_KEY_FILE:-$HOME/.config/nfsq/key}
NFSQ_QUEUES="14e 15e 15e_small 16e 16e_small cuda"
NFSQ_KEY=""
NFSQ_QUEUE=""

# Read the key.  curl is limited to https below, so a wrong URL fails before
# the key is sent anywhere.
nfsq_load_key() {
    command -v python3 > /dev/null || { echo "nfs_api.sh needs python3" >&2; return 1; }
    case "$NFSQ_URL" in
        https://*) ;;
        *) echo "NFSQ_URL must start with https://" >&2; return 1 ;;
    esac
    if [ ! -r "$NFSQ_KEY_FILE" ]; then
        echo "no NFS@Home API key: save it in $NFSQ_KEY_FILE (chmod 600)" >&2
        return 1
    fi
    case "$(stat -c %a "$NFSQ_KEY_FILE")" in
        [0-7]00) ;;
        *) echo "warning: other users can read $NFSQ_KEY_FILE; chmod 600 it" >&2 ;;
    esac
    NFSQ_KEY=$(tr -d '[:space:]' < "$NFSQ_KEY_FILE")
    [ -n "$NFSQ_KEY" ] || { echo "$NFSQ_KEY_FILE is empty" >&2; return 1; }
}

# nfsq_curl OUT CURL_ARGS...: one request with the key, reply body to OUT.
# Prints the HTTP status (000 if there was no reply) and returns curl's exit
# status.  The key header comes from a file descriptor, so ps does not show it.
nfsq_curl() {
    local out=$1; shift
    curl -S --proto =https --connect-timeout 30 -o "$out" -w '%{http_code}' \
         -H @<(printf 'X-API-Key: %s\n' "$NFSQ_KEY") "$@"
}

# Turns a JSON reply into shell assignments: J_<key> for its top-level
# values, N_<column> for the number in it, F_<type> (F_dat_gz, F_fb, ...)
# for the sizes of the number's files, and J_json=1 if it was JSON at all.
NFSQ_PY='
import json, re, shlex, sys
try:
    with open(sys.argv[1], encoding="utf-8", errors="replace") as f:
        d = json.load(f)
except (OSError, ValueError):
    d = None
if not isinstance(d, dict):
    print("J_json=0")
    sys.exit()
print("J_json=1")

def emit(prefix, k, v):
    if isinstance(v, bool):
        v = int(v)
    elif v is None:
        v = ""
    elif not isinstance(v, (str, int, float)):
        return
    print(prefix + re.sub(r"[^A-Za-z0-9_]", "_", str(k)) + "=" + shlex.quote(str(v)))

for k, v in d.items():
    emit("J_", k, v)
if isinstance(d.get("number"), dict):
    for k, v in d["number"].items():
        emit("N_", k, v)
files = d.get("files")
if isinstance(files, dict):
    files = list(files.items())
elif isinstance(files, list):
    files = [(e.get("file") or e.get("name"), e.get("size", e.get("bytes")))
             if isinstance(e, dict) else (e, None) for e in files]
else:
    files = []
for name, size in files:
    for t in ("dat.gz", "projection", "poly", "ini", "fb"):
        if isinstance(name, str) and (name == t or name.endswith("." + t)):
            emit("F_", t, size)
            break
'

# nfsq_parse FILE: set the variables above from the reply in FILE, clearing
# the ones from the previous reply.
nfsq_parse() {
    unset "${!J_@}" "${!N_@}" "${!F_@}"
    J_json=0
    eval "$(python3 -I -c "$NFSQ_PY" "$1")"
}

# nfsq_why CODE: why a request failed, after nfsq_parse of its reply
nfsq_why() {
    if [ "${1:-000}" = 000 ]; then
        echo "no reply from $NFSQ_URL"
    elif [ -n "${J_error:-}" ]; then
        echo "HTTP $1: $J_error"
    else
        echo "HTTP $1, and the reply is not from the API"
    fi
}

# nfsq_find NAME [QUEUE]: look NAME up in QUEUE, or in every queue, and set
# NFSQ_QUEUE and the nfsq_parse variables from its `get` reply.  A name that
# is in more than one queue needs QUEUE.
nfsq_find() {
    local name=$1 queues=${2:-$NFSQ_QUEUES} q code found="" dir
    dir=$(mktemp -d) || return 1
    for q in $queues; do
        code=$(nfsq_curl "$dir/$q" -s --max-time 60 -G \
                 --data-urlencode action=get --data-urlencode "queue=$q" \
                 --data-urlencode "name=$name" "$NFSQ_URL") || true
        nfsq_parse "$dir/$q"
        if [ "$code" = 200 ] && [ "${J_ok:-}" = 1 ]; then
            found="$found $q"
        elif [ "$code" != 404 ] || [ "$J_json" != 1 ]; then
            echo "looking up $name in queue $q: $(nfsq_why "$code")" >&2
            rm -rf "$dir"
            return 1
        fi
    done
    found=${found# }
    if [ -z "$found" ]; then
        echo "no number named $name in ${2:+queue }${2:-any queue}" >&2
    elif [ "$found" != "${found%% *}" ]; then
        echo "$name is in more than one queue ($found); pick one with -q" >&2
    else
        NFSQ_QUEUE=$found
        nfsq_parse "$dir/$found"
        rm -rf "$dir"
        return 0
    fi
    rm -rf "$dir"
    return 1
}

# nfsq_paste_url KEY: the link for a number's pastebin field.  Logs stored
# through the API are on the NFS@Home site; keys it does not have (404) are
# older pastebin.com ids.  If the site cannot be checked, it says so and
# assumes the site.
nfsq_paste_url() {
    local site="${NFSQ_URL%/*}/pastebin/$1" code
    code=$(curl -s --proto =https --max-time 30 -I -o /dev/null \
                -w '%{http_code}' "$site") || true
    case "$code" in
        404) printf 'https://pastebin.com/%s' "$1" ;;
        2??) printf '%s' "$site" ;;
        *)   echo "warning: could not check $site (HTTP $code); linking it" \
                  "anyway, though an older log may be on pastebin.com/$1" >&2
             printf '%s' "$site" ;;
    esac
}
