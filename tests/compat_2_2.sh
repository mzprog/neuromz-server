#!/usr/bin/env bash
# compat_2_2.sh — a data folder written by a 2.2.0 server, read by this one (2.3.0).
#
#   tests/compat_2_2.sh OLD_SERVER OLD_CLI NEW_SERVER NEW_CLI DIR EXAMPLES
#
# OLD_SERVER and OLD_CLI are built from the 2.2.0-dev branches, NEW_SERVER and NEW_CLI from these; DIR is a
# new folder of the test's own (absent or empty: the test deletes nothing); EXAMPLES is neuromz-cli/examples
# (xor.csv, names_en.txt).
#
# The old server makes the folder as a user would: datasets, models trained with saved versions (--as) and a
# checkpoint, a text model grown with `models grow` (in place and --as), a failed job, a cancelled one, a plan
# with its first stage done, the second paused and the rest queued behind it, and a plan stopped in the middle
# of a stage (a clean stop, as before an upgrade) after its 2.2 checkpoint. Then the new server starts on the same
# folder: every model, version, dataset and job is listed as before (the same program lists both), the saved
# versions give the same predictions, tests and generated text, the files written by the old server are unchanged,
# the stopped stage goes on from its 2.2 checkpoint, both plans run to their end, and the old program still works
# with the new server. (The new server takes the optimizer state out of the older versions of a model, as 2.3.0's
# round 5e meant: [storage] version_optimizer_state = newest. A version its log says it stripped may be smaller in
# the listing, by exactly what the log says, and its file may differ; the predictions check shows its weights kept.)
#
# Everything is inside DIR: HOME, the XDG folders and NEUROMZ_CLIENT_CONFIG point there, and the servers listen on
# a port of their own (never 6769). Nothing is read from or written to the user's own folders.
set -u
if [ $# -ne 6 ]; then
    sed -n 3,6p "$0" >&2
    exit 2
fi
OLD_SRV=$1 OLD_CLI=$2 NEW_SRV=$3 NEW_CLI=$4 DIR=$5 EX=$6
for f in "$OLD_SRV" "$OLD_CLI" "$NEW_SRV" "$NEW_CLI" "$EX/xor.csv" "$EX/names_en.txt"; do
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
TOK=compat-admin-token-0123456789abcdef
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
        --set "compute.max_ram_mb=2048" >>"$D/server.out" 2>&1 &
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

stop() { # a clean stop (SIGTERM), as before an upgrade
    kill -TERM "$PID" 2>/dev/null
    wait "$PID" 2>/dev/null
    PID=
}
trap '[ -n "$PID" ] && kill -KILL "$PID" 2>/dev/null' EXIT

CLI=$OLD_CLI
nmz() { "$CLI" "$@"; }
json() { "$NEW_CLI" --json "$@"; } # the same program lists both servers

# the versions the new server's log says it stripped of their optimizer state: {model: (bytes before, bytes after)}
STRIPPED='
def stripped(log):
    out = {}
    for line in open(log, errors="replace"):
        if "optimizer state taken out" not in line:
            continue
        f = dict(w.split("=", 1) for w in line.split() if "=" in w and not w.startswith("message="))
        if "model" in f and "bytes" in f and "bytes_before" in f:
            out[f["model"]] = (int(f["bytes_before"]), int(f["bytes"]))
    return out
'

# the program's --json: {"steps": [{"step", "ok", KEY: ...}]}; KEY's value
UNWRAP='
def unwrap(d, key):
    for s in d.get("steps", []):
        if isinstance(s, dict) and key in s:
            return s[key]
    return d.get(key)
'
jobs_of() { # MODEL: its jobs' ids, oldest first
    json jobs list --limit 1000 | python3 -c "$UNWRAP"'
import json, sys
items = unwrap(json.load(sys.stdin), "jobs") or []
print(" ".join(j["id"] for j in sorted(items, key=lambda j: int(j["id"][1:])) if j.get("model") == sys.argv[1]))' "$1"
}

field() { # ID PATH...: a field of a job's object (a.b.c), empty when absent
    local id=$1
    shift
    json jobs show "$id" | python3 -c "$UNWRAP"'
import json, sys
v = unwrap(json.load(sys.stdin), "job") or {}
for k in sys.argv[1:]:
    v = v.get(k) if isinstance(v, dict) else None
print("" if v is None else (json.dumps(v) if isinstance(v, (dict, list)) else v))' "$@"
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
ckpt_at_least() { [ "$(field "$1" checkpoint epoch)" -ge "$2" ] 2>/dev/null; }
ended() { case $(field "$1" state) in succeeded | failed | cancelled | interrupted) return 0 ;; esac; return 1; }

# ---------------------------------------------------------------- the data
cp "$EX/xor.csv" "$T/xor.csv"
head -n 301 "$EX/names_en.txt" >"$T/names.txt"
awk 'BEGIN { srand(7); print "a,b,y"; for (i = 0; i < 4000; i++) { a = int(rand() * 2); b = int(rand() * 2);
    printf "%d,%d,%d\n", a, b, (a + b) % 2 } }' >"$T/big.csv"
for k in 1 2 3 4; do
    awk -v s="$k" 'BEGIN { srand(s); print "a,b,y"; for (i = 0; i < 1500; i++) { a = rand(); b = rand();
        printf "%.4f,%.4f,%d\n", a, b, (a > 0.5) != (b > 0.5) } }' >"$T/p$k.csv"
done
printf '1,2,3,4,5\n2,3,4,5,6\n' >"$T/fourcols.csv"

echo "== the 2.2.0 server makes the folder"
start "$OLD_SRV"
check "datasets upload" nmz datasets upload "$T/xor.csv" "$T/big.csv" "$T/p1.csv" "$T/p2.csv" "$T/p3.csv" "$T/p4.csv"
check "new m-a" nmz new 2 8:tanh 1:sigmoid --seed 3 --name m-a
check "train m-a --label v1" nmz -m m-a train "$T/xor.csv" --epochs 200 --lr 0.5 --label v1
check "train m-a --label v2, a checkpoint every epoch" nmz -m m-a train "$T/xor.csv" --epochs 5 --checkpoint-every 1 --label v2
check "new m-t (a text model)" nmz new text 16 16:embed 16 16 96:out --vocab ascii --items --seed 42 --name m-t
check "train m-t" nmz -m m-t train "$T/names.txt" --epochs 2
check "models grow m-t (in place)" nmz models grow m-t --add 1
check "models grow m-t --as m-t2" nmz -m m-t models grow --add 1 --as m-t2
if nmz -m m-a train "$T/fourcols.csv" --inputs 0-3 --targets 4 --detach >"$T/fail.out" 2>&1; then
    bad "a job that fails (it did not)"
else
    ok "a job that fails"
fi
FAILED=$(jobs_of m-a | awk '{print $NF}')
check "new m-c" nmz new 2 64:relu 1:sigmoid --seed 4 --name m-c
check "a long job on m-c" nmz -m m-c train "$T/big.csv" --epochs 1000 --batch 1 --detach
LONG=$(jobs_of m-c | awk '{print $NF}')
wait_for 30 is_state "$LONG" running || bad "the long job runs"
check "new m-p" nmz new 2 16:relu 1:sigmoid --seed 5 --name m-p
check "a plan of 4 stages on m-p (they wait for the long job)" nmz -m m-p train "$T/p1.csv" "$T/p2.csv" "$T/p3.csv" "$T/p4.csv" --epochs 2 --stages --detach
read -r P1 P2 P3 P4 <<<"$(jobs_of m-p)"
check "pause stage 2 of the plan" nmz jobs pause "$P2"
check "new m-q" nmz new 2 16:relu 1:sigmoid --seed 6 --name m-q
check "a plan of 3 stages on m-q, a checkpoint every epoch" nmz -m m-q train "$T/p1.csv" "$T/p2.csv" "$T/p3.csv" --epochs 600 --batch 1 --checkpoint-every 1 --stages --detach
read -r Q1 Q2 Q3 <<<"$(jobs_of m-q)"
check "cancel the long job" nmz jobs cancel "$LONG"
wait_for 60 ended "$P1" && [ "$(field "$P1" state)" = succeeded ] && ok "stage 1 of the plan on m-p succeeded" ||
    bad "stage 1 of the plan on m-p: $(field "$P1" state)"
[ "$(field "$P2" state)" = queued ] && [ "$(field "$P2" paused)" = True ] && ok "stage 2 is paused" ||
    bad "stage 2: $(field "$P2" state) paused=$(field "$P2" paused)"
wait_for 300 ended "$Q1" && wait_for 120 ckpt_at_least "$Q2" 3 && ok "the plan on m-q: stage 1 done, stage 2 past its checkpoint at epoch 3" ||
    bad "m-q stage 2 checkpoint: $(field "$Q2" state) $(field "$Q2" checkpoint)"

# what the old server gives, to compare: predictions, tests, generated text; the listings; the files' hashes
predictions() { # OUT
    {
        echo "# m-a@v1 predict"; nmz -m m-a@v1 predict 1 0; nmz -m m-a@v1 predict 0 0
        echo "# m-a@v2 test"; nmz -m m-a@v2 test "$T/xor.csv"
        echo "# m-a@checkpoint test"; nmz -m m-a@checkpoint test "$T/xor.csv"
        echo "# m-t generate"; nmz -m m-t generate --seed 7 --count 3 --length 12
        echo "# m-t2 generate"; nmz -m m-t2 generate --seed 7 --count 3 --length 12
        echo "# m-t2 test"; nmz -m m-t2 test "$T/names.txt"
        echo "# m-p@stage1 test"; nmz -m m-p@stage1 test "$T/p1.csv"
    } 2>&1 | grep -v "computed on server\|generated on\|^Device\|^=> server " >"$1"
}
listings() { # OUT-PREFIX
    json models list >"$1.models.json"
    json datasets list >"$1.datasets.json"
    json jobs list --limit 1000 >"$1.jobs.json"
    for id in $(python3 -c "$UNWRAP"'
import json, sys
print(" ".join(j["id"] for j in unwrap(json.load(open(sys.argv[1])), "jobs") or []))' "$1.jobs.json"); do
        json jobs show "$id" >"$1.job-$id.json"
    done
}
predictions "$T/old.pred"
listings "$T/old"
(cd "$D" && find models datasets -type f ! -name '*.meta.json' ! -name '*.tmp' -print0 | sort -z | xargs -0 sha256sum) >"$T/old.files"
stop
QST=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1])).get("state"))' "$D/jobs/$Q2.json" 2>/dev/null)
case $QST in running | preparing | interrupted) ok "the 2.2.0 server stopped while stage 2 on m-q ran ($QST in its file)" ;;
*) bad "stage 2 on m-q had ended when the server stopped: $QST" ;; esac

echo "== the 2.3.0 server on the same folder"
start "$NEW_SRV"
CLI=$NEW_CLI
listings "$T/new"
python3 - "$T" "$P2" "$Q2" "$Q3" "$UNWRAP" "$STRIPPED" "$D/server.log" <<'PY' && ok "every model, version, dataset and job listed as before" || bad "the listings differ"
import json, sys, glob, os
t, p2, q2, q3 = sys.argv[1:5]
exec(sys.argv[5])
exec(sys.argv[6])
strip = stripped(sys.argv[7])
moving = {q2, q3}  # the stopped stage goes on, the one after it waits for it
moving_models = {"m-q", "m-q@checkpoint"}  # they train while the old server is listed
# a key of the old listing that the new one must give as it was: every key but these (keys the new server adds
# are allowed). A finished job's progress "batch" reads 0 after any restart, of 2.2.0 too: not in its job file
skip = {"last_used", "waiting", "queue_order", "order"}
def load(p):
    with open(p) as f:
        return json.load(f)
def items(d):
    for k in ("models", "datasets", "jobs"):
        if isinstance(unwrap(d, k), list):
            return unwrap(d, k)
    return []
def norm(v):
    if isinstance(v, float):
        return float("%.9g" % v)  # the job file keeps 9 digits (2.2.0); 2.2.0 itself read them back as floats
    if isinstance(v, list):
        return [norm(x) for x in v]
    if isinstance(v, dict):
        return {k: norm(x) for k, x in v.items()}
    return v
def differ(old, new, path=""):  # the old keys, as they were
    out = []
    if isinstance(old, dict) and isinstance(new, dict):
        for k in old:
            if k in skip or (path == "progress" and k == "batch"):
                continue
            if k not in new:
                out.append(f"{path}{k}: gone")
            else:
                out += differ(old[k], new[k], f"{path}{k}" if not path else f"{path}.{k}")
    elif norm(old) != norm(new):
        out.append(f"{path}: {old!r} -> {new!r}")
    return out
bad = 0
for kind, key in (("models", "name"), ("datasets", "name")):
    a = {x[key]: x for x in items(load(f"{t}/old.{kind}.json"))}
    b = {x[key]: x for x in items(load(f"{t}/new.{kind}.json"))}
    for n in sorted(set(a) - set(b)):
        print(f"     | {kind}: {n} is gone"); bad = 1
    for n in sorted(set(a) & set(b) - moving_models):
        if kind == "models" and n in strip and a[n].get("size") != b[n].get("size"):
            # stripped of its optimizer state: its size as the log says, the rest as it was
            before, after = strip[n]
            if (a[n].get("size"), b[n].get("size")) != (before, after):
                print(f"     | models {n} size: {a[n].get('size')!r} -> {b[n].get('size')!r}, the log's {before} -> {after}"); bad = 1
            a[n] = dict(a[n]); b[n] = dict(b[n])
            del a[n]["size"], b[n]["size"]
        for d in differ(a[n], b[n]):
            print(f"     | {kind} {n} {d}"); bad = 1
a = {x["id"]: x for x in items(load(f"{t}/old.jobs.json"))}
b = {x["id"]: x for x in items(load(f"{t}/new.jobs.json"))}
for i in sorted(set(a) - set(b)):
    print(f"     | job {i} is gone"); bad = 1
for i in sorted(set(a) & set(b)):
    old, new = load(f"{t}/old.job-{i}.json"), load(f"{t}/new.job-{i}.json")
    old, new = unwrap(old, "job") or {}, unwrap(new, "job") or {}
    if i in moving:  # the same job, of the same model and data
        for k in ("type", "model", "dataset", "owner", "project", "created", "request"):
            if norm(old.get(k)) != norm(new.get(k)):
                print(f"     | job {i} {k}: {old.get(k)!r} -> {new.get(k)!r}"); bad = 1
        continue
    for d in differ(old, new):
        print(f"     | job {i} {d}"); bad = 1
sys.exit(bad)
PY
[ "$(field "$P2" state)" = queued ] && [ "$(field "$P2" paused)" = True ] && ok "stage 2 on m-p is still paused" ||
    bad "stage 2 on m-p: $(field "$P2" state) paused=$(field "$P2" paused)"
predictions "$T/new.pred"
if cmp -s "$T/old.pred" "$T/new.pred"; then ok "the saved versions predict, test and generate as before"; else
    bad "the saved versions give other results"
    diff "$T/old.pred" "$T/new.pred" | head -20 | sed 's/^/     | /'
fi
check "the old program with the new server" "$OLD_CLI" models list
check "resume stage 2 on m-p" nmz jobs resume "$P2"
for id in $P1 $P2 $P3 $P4 $Q1 $Q2 $Q3; do
    wait_for 600 ended "$id"
    st=$(field "$id" state)
    [ "$st" = succeeded ] && ok "job $id succeeded" || bad "job $id: $st $(field "$id" error message)"
done
RE=$(field "$Q2" resumed epoch)
[ "${RE:-0}" -ge 3 ] 2>/dev/null && ok "the stopped stage went on from its 2.2 checkpoint (epoch $RE)" ||
    bad "the stopped stage did not go on from its checkpoint (resumed: $(field "$Q2" resumed))"
[ "$(field "$Q2" result epochs)" = 600 ] && ok "and trained its 600 epochs in all" || bad "its epochs: $(field "$Q2" result epochs)"
[ "$(field "$FAILED" state)" = failed ] && ok "the failed job is still failed" || bad "the failed job: $(field "$FAILED" state)"
[ "$(field "$LONG" state)" = cancelled ] && ok "the cancelled job is still cancelled" || bad "the cancelled job: $(field "$LONG" state)"
# the files the old server wrote and nothing has trained since: unchanged, byte for byte
(cd "$D" && find models datasets -type f ! -name '*.meta.json' ! -name '*.tmp' -print0 | sort -z | xargs -0 sha256sum) >"$T/new.files"
python3 - "$T/old.files" "$T/new.files" "$STRIPPED" "$D/server.log" "$D" <<'PY' && ok "the files written by the 2.2.0 server are there, unchanged (but those the plans trained, and the older versions stripped of their optimizer state, as the log says)" || bad "files changed or lost"
import os, sys
exec(sys.argv[3])
strip = stripped(sys.argv[4])
def read(p):
    return {l.split(None, 1)[1].strip(): l.split()[0] for l in open(p)}
a, b = read(sys.argv[1]), read(sys.argv[2])
trained = ("/m-p.nmz", "/m-q.nmz", "/m-q@checkpoint.nmz", "/m-p@checkpoint.nmz")  # the plans trained them
bad = n_strip = 0
for f in sorted(a):
    name = os.path.basename(f)[:-4] if f.endswith(".nmz") else None
    if f not in b:
        print(f"     | {f} is gone"); bad = 1
    elif a[f] != b[f] and not f.endswith(trained):
        if name in strip and os.path.getsize(os.path.join(sys.argv[5], f)) == strip[name][1]:
            n_strip += 1  # its optimizer state taken out: the size the log says
        else:
            print(f"     | {f} changed"); bad = 1
print(f"     | {n_strip} older version(s) stripped of their optimizer state, as the log says: {', '.join(sorted(strip)) or 'none'}")
sys.exit(bad)
PY
if grep -q "level=error" "$D/server.log"; then bad "errors in the log"; grep "level=error" "$D/server.log" | head -5 | sed 's/^/     | /'; else ok "no errors in the log"; fi
if grep -q 'its file was replaced and its metadata not yet written' "$D/server.log"; then bad "a 2.2.0 model taken for one cut short"; else ok "no 2.2.0 model taken for a write cut short"; fi
check "versions after the plans" json models list
stop
echo "$CHECKS checks, $FAILS failed"
[ "$FAILS" = 0 ]
