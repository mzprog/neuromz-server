# neuromz-server — design

Why the reference server of the
[NeuroMZ protocol](https://github.com/mzprog/neuromz-protocol) is built the
way it is. The protocol's own decisions are P1–P37 in
[its DESIGN](https://github.com/mzprog/neuromz-protocol/blob/master/docs/DESIGN.md)
(P18–P37: protocol 2, which 0.2.0 speaks; there is no HTTP any more);
the library's are 1–165 in
[neuromz/docs/DESIGN.md](https://github.com/mzprog/neuromz/blob/master/docs/DESIGN.md)
(158: threads; 159: models described in words; 160: stopping). Decisions
here are S1, S2, …; the code refers to them.

## Shape

```
          clients (neuromz --profile, neuromz-php, nmz-conformance)
                    │  protocol 2: frames on one TCP connection
   ┌────────────────▼─────────────────────────────────────────────┐
   │ conn.c    listener; a thread per connection: handshake       │
   │           (HMAC proofs), frames, uploads; a thread per       │
   │           request (max_inflight_per_connection)              │
   │ api.c     the operations: validate → run → answer            │
   │   ├─ store.c   models_dir / datasets_dir (atomic files)      │
   │   ├─ work.c    every library call; a net per request        │
   │   └─ jobs.c    queue → max_concurrent workers → events       │
   │ config.c  schema: defaults < file < env < flags              │
   │ auth.c  log.c  plat.c (Win32 / POSIX)  service.c (Windows)   │
   └────────────────┬─────────────────────────────────────────────┘
                    │  libneuromz (CPU, CUDA: a device per thread)
```

## Decisions

S1. **One process, threads, the library linked in.** Jobs and requests run
    in threads of one process, each with its own `nmz_net` (library
    decision 158). One process shares the CUDA context and its memory cap
    between jobs and makes the queue, progress and cancellation plain
    memory operations. The price is isolation: a crash in the library
    takes the server down (and the service manager restarts it); models on
    disk are safe (S9). Worker processes would isolate jobs, but would need
    an IPC protocol, one CUDA context each (hundreds of MiB per job on a
    6 GB card) and a second implementation of progress and cancel.

S2. **Our own listener, on the protocol's library.** 0.1 had its own
    HTTP/1.1 server; 0.2 speaks protocol 2 only (protocol decision P18),
    so `httpd.c`, CORS and SSE are gone and `conn.c` reads frames with
    `nmzp_frame_next` and payloads with `nmzp_decode` — one parser for the
    server, the program and the conformance suite, fuzzed once for all of
    them, and still no third-party code.

S3. **A thread per connection, a thread per request, both bounded.**
    A connection's thread reads its frames (and only it does: no locks on
    the input); each REQUEST runs in a thread of its own, so answers go out
    as they are ready, in any order (protocol decision P26); an upload's
    DATA frames are collected by the reader and the request starts once its
    END has checked out. Frames go out whole under the connection's send
    lock, so frames of several requests interleave but never mix; a
    request's last frame frees its id before it is sent. Up to
    `max_connections` connections (more get `too_many_connections` instead
    of a greeting) and `max_inflight_per_connection` requests each (more
    get `too_many_requests`). The same code on Windows and POSIX, no event
    loop; not built for ten thousand clients — a NeuroMZ server has tens.
    When a connection ends, its requests are aborted (subscriptions and
    downloads stop at once, a computation runs to its end) and the thread
    waits for them before the socket goes.

S4. **A thin portability layer.** `plat.c`: threads, locks, condition
    variables, files with UTF-8 paths (UTF-16 underneath on Windows),
    atomic replace, directory listing, signals; sockets are `nmzp`'s
    (Winsock / POSIX). No `#ifdef` outside these files and `service.c`.

S5. **Configuration: one schema, four layers, provenance.** Every key is
    one row of a table (section, key, type, default, range or choices,
    help). The INI parser, the environment variables
    (`NEUROMZ_SERVER_<SECTION>_<KEY>`), the flags (`--set section.key=v`
    and the short ones), the validation, `--print-config` and
    `--example-config` all read that table, so they cannot disagree; the
    committed `dist/server.conf.example` is tested to be what the program
    prints. Precedence defaults < file < environment < flags, as in most
    daemons; each value remembers where it came from. Default paths:
    Linux `/etc/neuromz/server.conf`, then `~/.config/neuromz/server.conf`;
    Windows `%ProgramData%\NeuroMZ\server.conf`; state under
    `~/.local/share/neuromz` (root: `/var/lib/neuromz`; systemd's
    StateDirectory when set) or `%ProgramData%\NeuroMZ`.

S6. **No TLS yet; 127.0.0.1 by default.** Protocol decision P25: the
    token never travels, but the rest is readable on the path, and a
    reverse proxy no longer helps (no HTTP). The README shows an SSH tunnel
    and a VPN for other machines, and the server warns when authentication
    is off on an address other machines can reach.

S7. **A tokens file, hashed, created once on a terminal.** `NAME
    PERMISSIONS TOKEN` lines, the token as `sha256:HEX` or plain text
    (hashed when read). A server started in a terminal without a tokens
    file creates one with an admin token and shows that token once; a
    service, systemd (whose journal would keep it) or a redirected stderr
    gets an error that says how to make one (`--new-token` prints a token
    and its line). Tokens are read at start; changing them is a restart.

S8. **The tokens file's hashes are the keys of the handshake.** The
    file keeps `SHA-256(token)` (S7); that is exactly the key `K` of
    protocol 2's HMAC challenge (protocol decision P24), so files and
    tokens of 0.1 work unchanged and the server still never sees a token.
    At load each entry gets its key id; a HELLO's key id is compared with
    every entry's, and for a match the expected proof is computed and
    compared with the client's in constant time, without stopping at the
    first difference or the first match; an unknown key id and a wrong
    proof get the same `unauthorized`. The server then proves the key back
    (`proof_s`). The file is now token-equivalent for this protocol (a
    stolen file lets its reader authenticate): it stays readable by the
    server's account only.

S9. **The store: names are file names, writes are atomic.** A model is
    `models_dir/NAME.nmz` plus `NAME.meta.json` (owner, storage, version,
    times, description); a dataset `datasets_dir/NAME.data` plus its
    metadata, or metadata alone for a registered path. Names pass
    `nmzp_name_valid` (protocol decision P8) before they are joined to a
    directory, so traversal is impossible by construction. Files are
    written to a temporary name and renamed into place under the store's
    lock: readers see the old or the new model, never half. Client models
    (`save=client`) live in `models_dir/.client/`, indexed in memory only;
    the directory is emptied at start. Registered paths are resolved
    (links included) and must stay under a `dataset_roots` entry.

S10. **Validate before the library.** The server checks everything it
    can before a library call: frame sizes (from the header, before the
    payload is read), payloads (the protocol's subset, 262 144 values, depth
    32), an upload's size before its first byte and its SHA-256 at its END,
    argument types, names, permissions and ownership, numbers and their
    ranges (epochs ≤ `max_epochs`, a non-negative seed, sample indices,
    float32 inputs in whole samples, counts and lengths of
    generation, trace events), a dataset's format at upload (its content
    when a job or request loads it), and every number in a model
    description against `max_layer_size` — before
    `nmz_model_new` allocates anything. A built model whose weights exceed
    `max_model_mb` is freed and refused. What remains is the library's own
    checks, whose messages are passed on (protocol decision P5). The limit
    is coarse: a model's memory is only known once it is built, and a
    precise budget needs a hook in the library (deferred).

S11. **A net per request.** Inference loads the model file into a net of
    its own for each request; a job loads its own. Nets are never shared
    between threads (library decision 158 makes that the rule), the stored
    file is the single source of truth, and a job writing a new version
    cannot disturb a prediction in flight. Loading costs milliseconds for
    the models NeuroMZ trains; a cache is deferred until it matters.

S12. **GPU memory: a shared cap, and a second chance alone.** The
    library's GPU memory limit (`max_vram_mb`, or what was free at start)
    is shared by all jobs. Predicting a job's peak memory is not exact
    (the library's workspaces depend on the batch and the model), so the
    server does not guess: a GPU job runs; if it runs out of memory while
    other GPU jobs run, it goes back to the queue marked to run alone and
    starts again when the GPU is free; out of memory alone, it fails with
    `out_of_memory` and a message to try a smaller batch. Every job
    reports its peak (`gpu_memory_peak_mb`).

S13. **Jobs live in memory.** The queue, running jobs and finished jobs
    (for `keep_finished_hours`) are kept in memory only; a restart forgets
    them. Their results that matter — trained models — are on disk
    already (S9), and a persistent job history would need a format,
    migration and clean-up for little gain in 0.x. Recorded as the choice
    the brief left open; a history file can come later without a protocol
    change.

S14. **Cancel through the library's callback.** A cancel sets a flag; the
    job's `on_batch` callback returns non-zero, and the library stops
    after the current batch (library decision 160). A queued job is
    removed at once. A cancelled job writes the batches it finished by the
    save rules (protocol decision P7). On shutdown every running job is
    cancelled the same way, so a SIGTERM or a service stop takes at most a
    batch.

S15. **Services: systemd and a native Windows service.** Linux runs the
    foreground mode under systemd (`dist/neuromz-server.service`: its own
    user, StateDirectory, hardening, SIGTERM for a clean stop). Windows
    has a real service (`--install-service` registers `NeuroMZServer`
    with the service manager, auto-start, LocalSystem; the manager starts
    `--service`; its stop control is the same clean shutdown) rather than
    a wrapper such as NSSM, so nothing else needs installing. Both read
    the same configuration.

S16. **Logs: logfmt, a line per connection, request and job event.**
    `ts=… level=… event=… key=value …`, one line each, flushed at once
    under a lock: readable by people, `grep` and log shippers. Connections
    log their session (`c12`, also in WELCOME), peer, user, permissions and
    client, and why they ended when they were refused; requests log the
    session, request id, user, operation, result (`ok` or the error's name),
    bytes and time; jobs log every state change with the model, dataset,
    device, save and user. Tokens never appear (they never arrive).

S17. **Progress events: numbered history, live batches.** Each job keeps
    its `state`, `epoch` and `end` events, encoded once (MessagePack) and
    numbered, replayed to late and returning subscribers (`after`,
    protocol decision P28); `batch` events are built live, at most four a
    second per subscription. A subscription ends with `end`, or with
    `cancelled` on ABORT; a quiet one gets a PING every 30 s. Jobs are
    freed at shutdown only after their subscribers have left.

S18. **One writer per model.** A job that will write its model
    (`save=server`, or a client model) claims it when it is submitted;
    while it is queued or running, the model cannot be deleted or
    overwritten and a second writing job is refused (`conflict`). A
    `save=client` job on a stored model writes a new model (`NAME.jID`), so
    several may train from the same model at once. Inference keeps reading
    the last written version (S11).

S19. **Tests drive the real program.** Unit tests cover the parts with
    rules (configuration and precedence, 0.1's keys, tokens and proofs,
    names and paths); the integration test starts the real server on a
    random port with known tokens and runs the protocol's conformance suite
    against it (the protocol's own refusals included), then malformed
    input (bytes that are not frames, HTTP, a slow handshake, a 4 GiB
    frame, random bytes), oversized models, many clients, many requests in
    flight on one connection, concurrent jobs, cancellation, a restart
    (with a 0.1 store's metadata), the log, and a fuzz phase of mutated
    frames;
    the GPU test (label `gpu`, skipped without one) runs jobs on the GPU.
    CI runs them under ASan + UBSan with a longer fuzz phase, and the
    protocol's own CI runs its conformance suite against this server.

S20. **Protocol keys, and 0.1's keys kept readable.** `[network]
    max_connections` (0.1's `max_clients`, still accepted), `idle_timeout_s`
    and `handshake_timeout_s`; `[limits] max_frame_mb` (the largest frame a
    client may send; files travel in chunks, so it bounds a request's
    arguments, not an upload) and `max_inflight_per_connection`. Durations
    keep the `_s` suffix of the other keys. 0.1's HTTP-only keys
    (`keep_alive_s`, `cors_origins`, `max_json_kb`, `header_timeout_s`,
    `body_timeout_s`) are reported at start (and by `--print-config`) and
    ignored, so a 0.1 configuration file keeps working.

S21. **The store's metadata stays JSON; descriptions are encoded once.**
    `NAME.meta.json` is the server's own file, for people too, so it stays
    JSON (`nmzp_json.h`). The model's description (the members of its
    model object: layers, configuration, …) is kept encoded in MessagePack
    (`desc_mp`, hex) and spliced into answers as it is
    (`nmzp_mw_members`), so a listing of many models loads none of them. A
    0.1 store (descriptions as JSON text) is described afresh from its
    `.nmz` files once, at start-up, and its metadata rewritten.

## Deferred

TLS (protocol decision P25: an SSH tunnel or a VPN for now); a persistent job history; a model cache for
inference; a precise memory budget while building a model (a library
hook); per-model access lists; reloading the tokens file without a restart;
several GPUs; macOS as a tested platform (it should build: POSIX).
