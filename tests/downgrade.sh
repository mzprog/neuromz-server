#!/usr/bin/env bash
# downgrade.sh — a jobs folder used by this server (2.3.0), then by an older one (before round 5c's ID.progress).
#
#   tests/downgrade.sh NEW_SERVER OLD_SERVER CLI DIR EXAMPLES
#
# NEW_SERVER is built from this tree, OLD_SERVER from an older one (2.2, or 2.3.0-dev before ID.progress); CLI is
# any 2.x `neuromz` program; DIR is a new folder of the test's own (absent or empty: the test deletes nothing outside
# it); EXAMPLES is neuromz-cli/examples (xor.csv).
#
# A running training job keeps its progress in ID.progress beside ID.json (README, "Jobs, storage and the save
# policy"). A clean stop removes it; a sudden stop (a crash, the process killed, a power cut) leaves it. An older
# server reads and writes only ID.json, so when it deletes such a job, ID.progress stays behind. The test shows
# that, and that this server never reads such a file as a later job of the same id (ids start again once every
# job is deleted: before round 5d's fix, that job read back as the deleted one after a restart). Then it follows
# the README's step for a downgrade (the server stopped, delete the jobs folder's *.progress before the older
# server starts): deleting the job on the older server leaves nothing of it.
#
# Everything is inside DIR: HOME, the XDG folders and NEUROMZ_CLIENT_CONFIG point there, and the servers listen on
# a port of their own (never 6769). Nothing is read from or written to the user's own folders.
set -u
if [ $# -ne 5 ]; then
    sed -n 3,4p "$0" >&2
    exit 2
fi
NEW_SRV=$1 OLD_SRV=$2 CLI=$3 DIR=$4 EX=$5
for f in "$NEW_SRV" "$OLD_SRV" "$CLI" "$EX/xor.csv"; do
    [ -f "$f" ] || { echo "no $f" >&2; exit 2; }
done
[ -n "$DIR" ] || { echo "DIR is empty" >&2; exit 2; }
case $DIR in /*) ;; *) DIR=$PWD/$DIR ;; esac
mkdir -p "$DIR"
[ -z "$(ls -A "$DIR")" ] || { echo "$DIR is not empty: give a new folder" >&2; exit 2; }
umask 077
D=$DIR/data T=$DIR/t
mkdir -p "$D" "$T" "$DIR/home"
export HOME=$DIR/home XDG_CONFIG_HOME=$DIR/home/.config XDG_STATE_HOME=$DIR/home/.local/state
export XDG_CACHE_HOME=$DIR/home/.cache XDG_DATA_HOME=$DIR/home/.local/share
export NEUROMZ_CLIENT_CONFIG=$DIR/client.conf
unset NEUROMZ_SERVER_CONFIG
TOK=downgrade-admin-token-0123456789abcdef
printf 'admin admin %s\n' "$TOK" >"$D/tokens.conf"
FAILS=0 CHECKS=0 PID= PORT=
ok() { CHECKS=$((CHECKS + 1)); echo "ok   $*"; }
bad() { CHECKS=$((CHECKS + 1)); FAILS=$((FAILS + 1)); echo "FAIL $*"; }
check() { # MESSAGE COMMAND...: the command succeeds
    local m=$1
    shift
    if "$@" >"$T/last.out" 2>&1; then ok "$m"; else bad "$m"; sed 's/^/     | /' "$T/last.out" | head -20; fi
}

start() { # SERVER: on the data folder, a port of its own; the client.conf names it
    rm -f "$D/port"
    "$1" --port 0 --port-file "$D/port" --models-dir "$D/models" --datasets-dir "$D/datasets" \
        --tokens-file "$D/tokens.conf" --log-file "$D/server.log" --set "auth.accounts_file=$D/accounts.json" \
        --set "jobs.dir=$D/jobs" --set "logging.audit_file=$D/audit.log" --set "jobs.max_concurrent=1" \
        --set "compute.backend=cpu" --set "compute.max_ram_mb=1024" >>"$D/server.out" 2>&1 &
    PID=$!
    local i=0
    while [ ! -s "$D/port" ] && [ $i -lt 300 ]; do sleep 0.1; i=$((i + 1)); done
    PORT=$(tr -d '\r\n' <"$D/port" 2>/dev/null)
    case $PORT in '' | *[!0-9]* | 0 | 6769)
        echo "FAIL: the server did not start (see $D/server.out)"
        kill "$PID" 2>/dev/null
        exit 1 ;;
    esac
    printf 'default = srv\n[srv]\nhost = 127.0.0.1:%s\ntoken = %s\nsave = server\n' "$PORT" "$TOK" >"$NEUROMZ_CLIENT_CONFIG"
}
stop() { # TERM (a clean stop) or KILL (a sudden one)
    kill "-$1" "$PID" 2>/dev/null
    wait "$PID" 2>/dev/null
    PID=
}
trap '[ -n "$PID" ] && kill -KILL "$PID" 2>/dev/null' EXIT

nmz() { "$CLI" "$@"; }
UNWRAP='
def unwrap(d, key):
    for s in d.get("steps", []):
        if isinstance(s, dict) and key in s:
            return s[key]
    return d.get(key)
'
field() { # ID KEY: a field of a job's object, empty when absent
    nmz --json jobs show "$1" | python3 -c "$UNWRAP"'
import json, sys
v = (unwrap(json.load(sys.stdin), "job") or {}).get(sys.argv[1])
print("" if v is None else v)' "$2"
}
last_job() { # MODEL: its newest job's id
    nmz --json jobs list --limit 1000 | python3 -c "$UNWRAP"'
import json, sys
items = [j for j in unwrap(json.load(sys.stdin), "jobs") or [] if j.get("model") == sys.argv[1]]
print(max(items, key=lambda j: int(j["id"][1:]))["id"] if items else "")' "$1"
}
wait_for() { # SECONDS COMMAND...: until the command succeeds
    local n=$(($1 * 10))
    shift
    while [ $n -gt 0 ]; do
        "$@" >/dev/null 2>&1 && return 0
        sleep 0.1
        n=$((n - 1))
    done
    return 1
}
is_state() { [ "$(field "$1" state)" = "$2" ]; }
epoch_at_least() { # ID N: its progress is at epoch N or later
    nmz --json jobs show "$1" | python3 -c "$UNWRAP"'
import json, sys
v = ((unwrap(json.load(sys.stdin), "job") or {}).get("progress") or {}).get("epoch") or 0
sys.exit(0 if v >= int(sys.argv[1]) else 1)' "$2"
}
files_of() { (cd "$D/jobs" && ls -A | grep "^$1\." | tr '\n' ' '); } # ID: the job's files in the jobs folder

awk 'BEGIN { srand(7); print "a,b,y"; for (i = 0; i < 4000; i++) { a = int(rand() * 2); b = int(rand() * 2);
    printf "%d,%d,%d\n", a, b, (a + b) % 2 } }' >"$T/big.csv"

# a job on the new server, stopped (HOW: TERM or KILL) while it trains past its first epochs; NAME is its model
run_and_stop() { # NAME HOW: sets JOB
    start "$NEW_SRV"
    check "new $1 (the new server)" nmz new 2 64:relu 1:sigmoid --seed 4 --name "$1"
    check "a long job on $1" nmz -m "$1" train "$T/big.csv" --epochs 10000 --batch 1 --detach
    JOB=$(last_job "$1")
    wait_for 60 epoch_at_least "$JOB" 2 && ok "$JOB trains (epoch 2 or later)" || bad "$JOB trains: $(field "$JOB" state)"
    stop "$2"
    if [ "$2" = KILL ]; then
        [ -f "$D/jobs/$JOB.progress" ] && ok "a sudden stop while $JOB ran leaves $JOB.progress" ||
            bad "no $JOB.progress after a sudden stop: $(files_of "$JOB")"
    else
        [ ! -f "$D/jobs/$JOB.progress" ] && ok "a clean stop while $JOB ran leaves no $JOB.progress" ||
            bad "$JOB.progress after a clean stop"
    fi
}
# the older server on the same folder: the job is there; it is cancelled and deleted; LEFT = its files left after
old_server_deletes() { # ID
    start "$OLD_SRV"
    [ -n "$(field "$1" state)" ] && ok "the older server lists $1 ($(field "$1" state))" || bad "the older server lists $1"
    nmz jobs cancel "$1" >/dev/null 2>&1
    wait_for 60 is_state "$1" cancelled || wait_for 1 is_state "$1" interrupted
    check "the older server deletes $1" nmz jobs delete "$1"
    [ -z "$(field "$1" id)" ] && ok "$1 is gone from the list" || bad "$1 is still listed"
    stop TERM
    LEFT=$(files_of "$1")
}

# a job of the new server, with the id JOB, that fails before it writes progress; then the new server restarts:
# is it still that job, of model NAME?
same_id_job() { # NAME
    start "$NEW_SRV"
    check "new $1 (the new server again)" nmz new 2 4:relu 1:sigmoid --seed 4 --name "$1"
    nmz -m "$1" train "$T/fourcols.csv" --inputs 0-3 --targets 4 --detach >/dev/null 2>&1
    wait_for 60 is_state "$JOB" failed && [ "$(field "$JOB" model)" = "$1" ] && ok "a new $JOB on $1 failed" ||
        bad "a new $JOB on $1: $(field "$JOB" state) $(field "$JOB" model)"
    stop TERM
    start "$NEW_SRV"
    [ "$(field "$JOB" model)" = "$1" ] && [ "$(field "$JOB" state)" = failed ] &&
        ok "after a restart, $JOB reads back as itself" ||
        bad "after a restart, $JOB reads back as $(field "$JOB" model) $(field "$JOB" state), not $1 failed"
    check "delete $JOB" nmz jobs delete "$JOB"
    stop TERM
}
printf '1,2,3,4,5\n2,3,4,5,6\n' >"$T/fourcols.csv"

echo "== without the step: what an older server leaves behind"
mkdir -p "$D/jobs"
run_and_stop m-term TERM
old_server_deletes "$JOB"
[ -z "$LEFT" ] && ok "after a clean stop, deleting $JOB on the older server leaves nothing of it" ||
    bad "after a clean stop, $JOB left: $LEFT"
run_and_stop m-kill KILL
old_server_deletes "$JOB"
[ "$LEFT" = "$JOB.progress " ] && ok "after a sudden stop, the older server left $JOB.progress behind" ||
    bad "after the older server deleted $JOB, its files are: '$LEFT' (expected $JOB.progress)"
same_id_job m-again

echo "== with the step: the README's downgrade"
run_and_stop s-kill KILL
for f in "$D"/jobs/*.progress; do rm -f "$f"; done # the step (the new server stopped, the older one not started)
old_server_deletes "$JOB"
[ -z "$LEFT" ] && ok "after the step, deleting $JOB on the older server leaves nothing of it" ||
    bad "after the step, $JOB left: $LEFT"
[ -z "$(cd "$D/jobs" && ls -A | grep '\.progress$')" ] && ok "no .progress file in the jobs folder" ||
    bad "progress files left: $(cd "$D/jobs" && ls -A | grep '\.progress$' | tr '\n' ' ')"

echo "== $CHECKS checks, $FAILS failed"
[ $FAILS -eq 0 ]
